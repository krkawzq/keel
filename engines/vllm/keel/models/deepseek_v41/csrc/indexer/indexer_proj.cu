// SM90a Hopper TMA 2D + WGMMA + Cluster DSMEM native small-T Indexer & Compressor projections.
// Eliminates tiny-T cuBLAS split-K overhead across:
// - indexer.weights_proj [32, 5120] BF16 (Split-K=32 mma.m16n8k16 -> 128 CTAs)
// - compressor.fused_wkv_wgate [1024, 5120] / [512, 5120] BF16 (TMA 2D + BF16 WGMMA + Cluster DSMEM)
// - fused indexer.wk [128, 512] BF16 + RMSNorm + RoPE + MXFP4 K cache store (16-CTA mma + last-CTA fuse)
// - fused indexer.wq_b [4096, 1280] (BF16 or FP8) + RoPE + MXFP4 Q quant + weights scaling (TMA 2D + WGMMA)

#include "indexer/indexer_proj.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace keel_deepseek_v41::indexer {
namespace {

inline constexpr int kIdxHeadDim = 128;
inline constexpr int kIdxHalfRope = 32;
inline constexpr int kIdxLatentDim = 512;
inline constexpr float kE2m1Max = 6.0f;
inline constexpr float kAmaxFloor = 6.0f * 1.1754943508222875e-38f;  // 6 * 2^-126

__device__ __forceinline__ float bf16_lo(std::uint32_t packed) {
    return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float bf16_hi(std::uint32_t packed) {
    return __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ float bf16_roundtrip(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ std::uint32_t f32x2_to_bf16x2_u32(float a, float b) {
    std::uint32_t out;
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float e8m0_to_f32(std::uint8_t s) {
    return (s == 0u) ? 0x1p-127f : __uint_as_float(static_cast<std::uint32_t>(s) << 23);
}

__device__ __forceinline__ std::uint8_t encode_mxfp8_e8m0(float amax, float& inv_scale) {
    const float clamped = fmaxf(amax, 1e-4f);
    const float ratio = clamped * (1.0f / 448.0f);
    const std::uint32_t bits = __float_as_uint(ratio);
    int exp_u = static_cast<int>((bits + 0x007fffffu) >> 23);
    exp_u = exp_u < 1 ? 1 : (exp_u > 253 ? 253 : exp_u);
    inv_scale = __uint_as_float(static_cast<std::uint32_t>(254 - exp_u) << 23);
    return static_cast<std::uint8_t>(exp_u);
}

__device__ __forceinline__ std::uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    std::uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ std::uint32_t smem_u32(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int swizzle_128b(int row, int col_byte) {
    return row * 128 + (col_byte ^ ((row & 7) << 4));
}

__device__ __forceinline__ std::uint32_t make_wgmma_desc_lo_128b(const void* tile) {
    return ((smem_u32(tile) & 0x3ffffu) >> 4) | (1u << 16);
}

__device__ __forceinline__ std::uint64_t make_wgmma_desc_from_lo_128b(std::uint32_t desc_lo) {
    return static_cast<std::uint64_t>(desc_lo) | (64ull << 32) | (1ull << 62);
}

__device__ __forceinline__ void mbarrier_init_cta(std::uint64_t* bar, std::uint32_t arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(arrivals) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx_cta(std::uint64_t* bar, std::uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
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

template <int N_ELEMS>
__device__ __forceinline__ void wgmma_fence_operands(float (&regs)[N_ELEMS]) {
#pragma unroll
    for (int i = 0; i < N_ELEMS; ++i) {
        asm volatile("" : "+f"(regs[i]) :: "memory");
    }
}

__device__ __forceinline__ void wgmma_bf16_acc_8(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[4]) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

__device__ __forceinline__ void wgmma_bf16_acc_16(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[8]) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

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

__device__ __forceinline__ void mbarrier_arrive_cta(std::uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void tma_bulk_1d_cta(
    void* dst, const void* src, std::uint32_t bytes, std::uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar))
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

__device__ __forceinline__ void wgmma_e4m3_acc_32(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[16]) {
    asm volatile(
        "{ .reg .pred p; setp.eq.b32 p, 0, 0;"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

__device__ __forceinline__ void wgmma_e4m3_overwrite_128(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[64]) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1;"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]),
          "=f"(c[4]), "=f"(c[5]), "=f"(c[6]), "=f"(c[7]),
          "=f"(c[8]), "=f"(c[9]), "=f"(c[10]), "=f"(c[11]),
          "=f"(c[12]), "=f"(c[13]), "=f"(c[14]), "=f"(c[15]),
          "=f"(c[16]), "=f"(c[17]), "=f"(c[18]), "=f"(c[19]),
          "=f"(c[20]), "=f"(c[21]), "=f"(c[22]), "=f"(c[23]),
          "=f"(c[24]), "=f"(c[25]), "=f"(c[26]), "=f"(c[27]),
          "=f"(c[28]), "=f"(c[29]), "=f"(c[30]), "=f"(c[31]),
          "=f"(c[32]), "=f"(c[33]), "=f"(c[34]), "=f"(c[35]),
          "=f"(c[36]), "=f"(c[37]), "=f"(c[38]), "=f"(c[39]),
          "=f"(c[40]), "=f"(c[41]), "=f"(c[42]), "=f"(c[43]),
          "=f"(c[44]), "=f"(c[45]), "=f"(c[46]), "=f"(c[47]),
          "=f"(c[48]), "=f"(c[49]), "=f"(c[50]), "=f"(c[51]),
          "=f"(c[52]), "=f"(c[53]), "=f"(c[54]), "=f"(c[55]),
          "=f"(c[56]), "=f"(c[57]), "=f"(c[58]), "=f"(c[59]),
          "=f"(c[60]), "=f"(c[61]), "=f"(c[62]), "=f"(c[63])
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
__device__ __forceinline__ void wgmma_e4m3_overwrite_n(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[N_MMA / 2]) {
    if constexpr (N_MMA == 32) {
        wgmma_e4m3_overwrite_32(a_desc, b_desc, c);
    } else {
        static_assert(N_MMA == 128);
        wgmma_e4m3_overwrite_128(a_desc, b_desc, c);
    }
}

template <int N_MMA>
__device__ __forceinline__ void wgmma_e4m3_acc_n(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[N_MMA / 2]) {
    if constexpr (N_MMA == 32) {
        wgmma_e4m3_acc_32(a_desc, b_desc, c);
    } else {
        static_assert(N_MMA == 128);
        wgmma_e4m3_acc_128(a_desc, b_desc, c);
    }
}

__device__ __forceinline__ void decode_idx_unit_swizzled(
    int unit, int m_tiles, int n_tiles, int& m_tile, int& n_tile) {
    if (m_tiles >= 4 && n_tiles >= 4) {
        constexpr int kGroupM = 4;
        const int units_per_strip = kGroupM * n_tiles;
        const int strip = unit / units_per_strip;
        const int m_start = strip * kGroupM;
        const int m_rem = m_tiles - m_start;
        const int strip_m = (m_rem < kGroupM) ? m_rem : kGroupM;
        const int local = unit - strip * units_per_strip;
        n_tile = local / strip_m;
        m_tile = m_start + (local - n_tile * strip_m);
    } else {
        n_tile = unit / m_tiles;
        m_tile = unit - n_tile * m_tiles;
    }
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

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float group8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ std::uint32_t e2m1_rn(float y) {
    const float a = fabsf(y);
    const std::uint32_t m =
        static_cast<std::uint32_t>(a > 0.25f) +
        static_cast<std::uint32_t>(a >= 0.75f) +
        static_cast<std::uint32_t>(a > 1.25f) +
        static_cast<std::uint32_t>(a >= 1.75f) +
        static_cast<std::uint32_t>(a > 2.5f) +
        static_cast<std::uint32_t>(a >= 3.5f) +
        static_cast<std::uint32_t>(a > 5.0f);
    return (y < 0.0f && m != 0u) ? (8u | m) : m;
}

__device__ __forceinline__ std::uint32_t compute_ue8m0(float amax) {
    const float clamped = fmaxf(amax, kAmaxFloor);
    const float ratio = clamped * (1.0f / kE2m1Max);
    const std::uint32_t bits = __float_as_uint(ratio);
    const std::uint32_t exp = ((bits + 0x7fffffu) >> 23) & 0xffu;
    return min(max(exp, 1u), 254u);
}

inline CUtensorMap make_u8_tma_map(const void* ptr, int rows, int cols_bytes, int box_rows = 64, int box_cols = 128) {
    CUtensorMap map{};
    const std::uint64_t gdim[2] = {static_cast<std::uint64_t>(cols_bytes), static_cast<std::uint64_t>(rows)};
    const std::uint64_t gstr[1] = {static_cast<std::uint64_t>(cols_bytes)};
    const std::uint32_t bdim[2] = {static_cast<std::uint32_t>(box_cols), static_cast<std::uint32_t>(box_rows)};
    const std::uint32_t estr[2] = {1u, 1u};
    cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return map;
}

inline bool is_proj_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(stream, &cap_status);
    if (err == cudaErrorStreamCaptureImplicit) return true;
    return (err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
}

template <typename KernelFn>
inline cudaError_t ensure_proj_smem(KernelFn fn, std::size_t smem_bytes, cudaStream_t stream) {
    if (smem_bytes <= 48u * 1024u) return cudaSuccess;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return cudaGetLastError();
    static std::mutex mu;
    static std::unordered_map<std::uintptr_t, std::size_t> configured;
    const std::uintptr_t key =
        reinterpret_cast<std::uintptr_t>(fn) ^ (static_cast<std::uintptr_t>(dev) * 0x9e3779b97f4a7c15ull);
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = configured.find(key);
        if (it != configured.end() && it->second >= smem_bytes) return cudaSuccess;
    }
    if (is_proj_stream_capturing(stream)) {
        return cudaErrorStreamCaptureUnsupported;
    }
    cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    if (err != cudaSuccess) return err;
    {
        std::lock_guard<std::mutex> lock(mu);
        configured[key] = smem_bytes;
    }
    return cudaSuccess;
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_cluster_kernel(
    KernelFn kernel, dim3 grid, dim3 block, std::size_t smem_bytes, cudaStream_t stream, int cluster_x, Args... args) {
    if (cluster_x > 1) {
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = smem_bytes;
        config.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim.x = static_cast<unsigned int>(cluster_x);
        attr.val.clusterDim.y = 1;
        attr.val.clusterDim.z = 1;
        config.attrs = &attr;
        config.numAttrs = 1;
        return cudaLaunchKernelEx(&config, kernel, args...);
    }
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
}

// ============================================================================
// 1. Tiny-N Split-K=32 BF16 MMA Kernel (weights_proj [32, 5120] -> 128 CTAs!)
// ============================================================================

inline constexpr int kWpMaxNTiles = 16;
inline constexpr int kWpMaxMTiles = 4;
inline constexpr int kWpSplitK = 16;
__device__ float g_wp_partials[kWpMaxMTiles][kWpMaxNTiles][kWpSplitK][16][8];
__device__ std::uint32_t g_wp_counters[kWpMaxMTiles][kWpMaxNTiles];

template <bool HAS_M_HI>
__global__ void __launch_bounds__(128)
bf16_linear_tiny_n_mma_kernel(IndexerBf16LinearParams p) {
    const int n_tile = static_cast<int>(blockIdx.x);
    const int k_split = static_cast<int>(blockIdx.y);
    const int m_tile = static_cast<int>(blockIdx.z);
    const int n_base = n_tile * 8;
    const int t0 = m_tile * 16;
    if (n_base >= p.N || t0 >= p.T) return;

    const int n_tok = min(16, p.T - t0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ alignas(16) std::uint32_t b_smem[4][8][20];
    __shared__ float red_smem[4][16][8];

    const int total_k32 = p.K >> 5;
    const int k32_begin = (total_k32 * k_split) / kWpSplitK;
    const int k32_end = (total_k32 * (k_split + 1)) / kWpSplitK;

    const int k_u32 = p.K >> 1;
    const auto* x_u32 = reinterpret_cast<const std::uint32_t*>(p.x + static_cast<std::int64_t>(t0) * p.K);
    const auto* w_u4 = reinterpret_cast<const uint4*>(p.weight + static_cast<std::int64_t>(n_base + g) * p.K);
    const bool valid_n = (n_base + g < p.N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int ks = k32_begin + warp; ks < k32_end; ks += 4) {
        const uint4 wv = valid_n ? ld_cs_u4(w_u4 + ks * 4 + t) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_smem[warp][g][t * 4]) = wv;
        __syncwarp();

        const int ku = ks * 16;
        {
            const std::uint32_t a0 = (g < n_tok) ? __ldg(x_u32 + static_cast<std::int64_t>(g) * k_u32 + ku + t) : 0u;
            const std::uint32_t a2 = (g < n_tok) ? __ldg(x_u32 + static_cast<std::int64_t>(g) * k_u32 + ku + t + 4) : 0u;
            std::uint32_t a1 = 0u, a3 = 0u;
            if constexpr (HAS_M_HI) {
                if (g + 8 < n_tok) {
                    a1 = __ldg(x_u32 + static_cast<std::int64_t>(g + 8) * k_u32 + ku + t);
                    a3 = __ldg(x_u32 + static_cast<std::int64_t>(g + 8) * k_u32 + ku + t + 4);
                }
            }
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_smem[warp][g][t], b_smem[warp][g][t + 4]);
        }
        {
            const std::uint32_t a0 = (g < n_tok) ? __ldg(x_u32 + static_cast<std::int64_t>(g) * k_u32 + ku + 8 + t) : 0u;
            const std::uint32_t a2 = (g < n_tok) ? __ldg(x_u32 + static_cast<std::int64_t>(g) * k_u32 + ku + 8 + t + 4) : 0u;
            std::uint32_t a1 = 0u, a3 = 0u;
            if constexpr (HAS_M_HI) {
                if (g + 8 < n_tok) {
                    a1 = __ldg(x_u32 + static_cast<std::int64_t>(g + 8) * k_u32 + ku + 8 + t);
                    a3 = __ldg(x_u32 + static_cast<std::int64_t>(g + 8) * k_u32 + ku + 8 + t + 4);
                }
            }
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_smem[warp][g][t + 8], b_smem[warp][g][t + 12]);
        }
    }

    red_smem[warp][g][2 * t] = d0;
    red_smem[warp][g][2 * t + 1] = d1;
    if constexpr (HAS_M_HI) {
        red_smem[warp][g + 8][2 * t] = d2;
        red_smem[warp][g + 8][2 * t + 1] = d3;
    }
    __syncthreads();

    const int r = tid >> 3;
    const int c = tid & 7;
    if (r < n_tok) {
        const float s = (red_smem[0][r][c] + red_smem[1][r][c]) +
                        (red_smem[2][r][c] + red_smem[3][r][c]);
        g_wp_partials[m_tile][n_tile][k_split][r][c] = s;
    }
    __threadfence();
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        const std::uint32_t prev = atomicAdd(&g_wp_counters[m_tile][n_tile], 1u);
        is_last = (prev == static_cast<std::uint32_t>(kWpSplitK - 1)) ? 1 : 0;
        if (is_last) g_wp_counters[m_tile][n_tile] = 0u;
    }
    __syncthreads();

    if (is_last && r < n_tok && n_base + c < p.N) {
        float tot = 0.0f;
#pragma unroll
        for (int ks = 0; ks < kWpSplitK; ++ks) {
            tot += g_wp_partials[m_tile][n_tile][ks][r][c];
        }
        const std::int64_t off = static_cast<std::int64_t>(t0 + r) * p.N + (n_base + c);
        if (p.out_fp32) {
            static_cast<float*>(p.out)[off] = tot;
        } else {
            static_cast<__nv_bfloat16*>(p.out)[off] = __float2bfloat16_rn(tot);
        }
    }
}

// ============================================================================
// 1B. Zero-Split-K, Zero-Fence Tiny-N BF16 Linear (weights_proj [32, 5120])
// 32 CTAs (1 row/CTA) x 320 threads (10 warps) -> EXACTLY 2 uint4s/thread for K=5120!
// ZERO Split-K, ZERO __threadfence(), ZERO global partials, ONLY 1 __syncthreads()!
// ============================================================================

template <int MAX_T, bool OUT_FP32>
__global__ void __launch_bounds__(320)
bf16_linear_tiny_n_nosplit_kernel(IndexerBf16LinearParams p) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= p.N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_u4 = p.K >> 3;  // 8 BF16s per uint4 (640 for K=5120)
    const int T = p.T;

    const auto* w_u4 = reinterpret_cast<const uint4*>(p.weight + static_cast<std::int64_t>(row) * p.K);
    const auto* x_u4 = reinterpret_cast<const uint4*>(p.x);

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int i = tid; i < k_u4; i += 320) {
        const uint4 wv = ld_cs_u4(w_u4 + i);
        const float w0 = bf16_lo(wv.x), w1 = bf16_hi(wv.x);
        const float w2 = bf16_lo(wv.y), w3 = bf16_hi(wv.y);
        const float w4 = bf16_lo(wv.z), w5 = bf16_hi(wv.z);
        const float w6 = bf16_lo(wv.w), w7 = bf16_hi(wv.w);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const uint4 xv = __ldg(x_u4 + static_cast<std::int64_t>(t) * k_u4 + i);
                acc[t] = fmaf(w0, bf16_lo(xv.x), acc[t]);
                acc[t] = fmaf(w1, bf16_hi(xv.x), acc[t]);
                acc[t] = fmaf(w2, bf16_lo(xv.y), acc[t]);
                acc[t] = fmaf(w3, bf16_hi(xv.y), acc[t]);
                acc[t] = fmaf(w4, bf16_lo(xv.z), acc[t]);
                acc[t] = fmaf(w5, bf16_hi(xv.z), acc[t]);
                acc[t] = fmaf(w6, bf16_lo(xv.w), acc[t]);
                acc[t] = fmaf(w7, bf16_hi(xv.w), acc[t]);
            }
        }
    }

    __shared__ float smem[10][MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            const float s = warp_reduce_sum(acc[t]);
            if (lane == 0) smem[warp][t] = s;
        }
    }
    __syncthreads();

    if (tid < T) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 10; ++w) tot += smem[w][tid];
        const std::int64_t off = static_cast<std::int64_t>(tid) * p.N + row;
        if constexpr (OUT_FP32) {
            static_cast<float*>(p.out)[off] = tot;
        } else {
            static_cast<__nv_bfloat16*>(p.out)[off] = __float2bfloat16_rn(tot);
        }
    }
}

// ============================================================================
// 1B. Zero-Split-K, Zero-Fence Tiny-N Permutation-Invariant MMA (weights_proj [32, 5120])
// 16 CTAs (2 rows/CTA) x 512 threads (16 warps) -> ONLY 10 K=32 steps/warp!
// ZERO Split-K, ZERO __threadfence(), ZERO b_smem, CONSTANT latency across T=1..8!
// ============================================================================

template <bool HAS_M_HI, bool OUT_FP32>
__global__ void __launch_bounds__(512, 1)
bf16_linear_tiny_n_perm_mma_kernel(IndexerBf16LinearParams p) {
    const int n_base = static_cast<int>(blockIdx.x) * 2;
    const int m_tile = static_cast<int>(blockIdx.y);
    const int t0 = m_tile * 16;
    if (n_base >= p.N || t0 >= p.T) return;
    const int n_tok = min(16, p.T - t0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..15 -> 16 K-slices!
    const int lane = tid & 31;
    const int g = lane >> 2;    // 0..7
    const int t = lane & 3;     // 0..3

    const int total_k32 = p.K >> 5;
    const int k_u4 = p.K >> 3;
    const auto* x_u4 = reinterpret_cast<const uint4*>(p.x + static_cast<std::int64_t>(t0) * p.K);
    const bool valid_n = (g < 2) && (n_base + g < p.N);
    const auto* w_u4 = valid_n
        ? reinterpret_cast<const uint4*>(p.weight + static_cast<std::int64_t>(n_base + g) * p.K)
        : nullptr;
    const bool valid_t0 = (g < n_tok);
    const bool valid_t1 = HAS_M_HI && (g + 8 < n_tok);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

#pragma unroll 4
    for (int ks = warp; ks < total_k32; ks += 16) {
        const int off_u4 = ks * 4 + t;
        const uint4 w0 = valid_n ? ld_cs_u4(w_u4 + off_u4) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x0 = valid_t0 ? __ldg(x_u4 + static_cast<std::int64_t>(g) * k_u4 + off_u4)
                                  : make_uint4(0u, 0u, 0u, 0u);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, 0u, w0.y, 0u, x0.x, x0.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, 0u, w0.w, 0u, x0.z, x0.w);
        if constexpr (HAS_M_HI) {
            const uint4 x1 = valid_t1 ? __ldg(x_u4 + static_cast<std::int64_t>(g + 8) * k_u4 + off_u4)
                                      : make_uint4(0u, 0u, 0u, 0u);
            mma_m16n8k16_bf16(e0, e1, e2, e3, w0.x, 0u, w0.y, 0u, x1.x, x1.y);
            mma_m16n8k16_bf16(e0, e1, e2, e3, w0.z, 0u, w0.w, 0u, x1.z, x1.w);
        }
    }

    __shared__ float red_smem[16][HAS_M_HI ? 16 : 8][2];
    if (g < 2) {
        red_smem[warp][2 * t][g] = d0;
        red_smem[warp][2 * t + 1][g] = d1;
        if constexpr (HAS_M_HI) {
            red_smem[warp][8 + 2 * t][g] = e0;
            red_smem[warp][8 + 2 * t + 1][g] = e1;
        }
    }
    __syncthreads();

    constexpr int kOutThreads = HAS_M_HI ? 32 : 16;
    if (tid < kOutThreads) {
        const int r = tid >> 1;  // token 0..7 (or 0..15)
        const int c = tid & 1;   // row 0..1
        if (r < n_tok && n_base + c < p.N) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) tot += red_smem[w][r][c];
            const std::int64_t off = static_cast<std::int64_t>(t0 + r) * p.N + (n_base + c);
            if constexpr (OUT_FP32) {
                static_cast<float*>(p.out)[off] = tot;
            } else {
                static_cast<__nv_bfloat16*>(p.out)[off] = __float2bfloat16_rn(tot);
            }
        }
    }
}

// ============================================================================
// 1C. Permutation-Invariant Zero-SMEM, Zero-Cluster mma.m16n8k16
// Computes D = W * X^T directly from coalesced uint4 loads with ZERO b_smem,
// ZERO __syncwarp(), ZERO Cluster, ZERO TMA, ZERO Split-K global reduction!
// 16 warps/CTA (512 threads) = ONLY 10 K=32 steps/warp for K=5120 -> 2x HBM MLP!
// ============================================================================

template <bool HAS_M_HI, bool OUT0_FP32, bool OUT1_FP32, bool HAS_SECOND>
__global__ void __launch_bounds__(512, 1)
bf16_linear_dual_perm_mma_kernel(IndexerBf16DualLinearParams p) {
    const int n_tiles0 = (p.N0 + 7) >> 3;
    const int cta_x = static_cast<int>(blockIdx.x);
    const int m_tile = static_cast<int>(blockIdx.y);
    const int t0 = m_tile * 16;
    if (t0 >= p.T) return;

    const bool use_second = HAS_SECOND && (cta_x >= n_tiles0);
    const int n_tile = use_second ? (cta_x - n_tiles0) : cta_x;
    const int N_cur = use_second ? p.N1 : p.N0;
    const int n_base = n_tile * 8;
    if (n_base >= N_cur) return;

    const __nv_bfloat16* w_base = use_second ? p.weight1 : p.weight0;
    void* out_base = use_second ? p.out1 : p.out0;

    const int n_tok = min(16, p.T - t0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..15 -> splits K into 16 slices!
    const int lane = tid & 31;
    const int g = lane >> 2;    // 0..7 (row offset for W, token offset for X)
    const int t = lane & 3;     // 0..3 (uint4 offset within K=32)

    const int total_k32 = p.K >> 5;
    const int k_u4 = p.K >> 3;
    const auto* x_u4 = reinterpret_cast<const uint4*>(p.x + static_cast<std::int64_t>(t0) * p.K);
    const auto* w_u4 = reinterpret_cast<const uint4*>(w_base + static_cast<std::int64_t>(n_base + g) * p.K);
    const bool valid_n = (n_base + g < N_cur);
    const bool valid_t0 = (g < n_tok);
    const bool valid_t1 = HAS_M_HI && (g + 8 < n_tok);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

#pragma unroll 4
    for (int ks = warp; ks < total_k32; ks += 16) {
        const int off_u4 = ks * 4 + t;
        const uint4 w0 = valid_n ? ld_cs_u4(w_u4 + off_u4) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x0 = valid_t0 ? __ldg(x_u4 + static_cast<std::int64_t>(g) * k_u4 + off_u4)
                                  : make_uint4(0u, 0u, 0u, 0u);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, 0u, w0.y, 0u, x0.x, x0.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, 0u, w0.w, 0u, x0.z, x0.w);
        if constexpr (HAS_M_HI) {
            const uint4 x1 = valid_t1 ? __ldg(x_u4 + static_cast<std::int64_t>(g + 8) * k_u4 + off_u4)
                                      : make_uint4(0u, 0u, 0u, 0u);
            mma_m16n8k16_bf16(e0, e1, e2, e3, w0.x, 0u, w0.y, 0u, x1.x, x1.y);
            mma_m16n8k16_bf16(e0, e1, e2, e3, w0.z, 0u, w0.w, 0u, x1.z, x1.w);
        }
    }

    __shared__ float red_smem[16][HAS_M_HI ? 16 : 8][9];
    red_smem[warp][2 * t][g] = d0;
    red_smem[warp][2 * t + 1][g] = d1;
    if constexpr (HAS_M_HI) {
        red_smem[warp][8 + 2 * t][g] = e0;
        red_smem[warp][8 + 2 * t + 1][g] = e1;
    }
    __syncthreads();

    constexpr int kOutThreads = HAS_M_HI ? 128 : 64;
    if (tid < kOutThreads) {
        const int r = tid >> 3;  // token 0..7 (or 0..15)
        const int c = tid & 7;   // output row 0..7
        if (r < n_tok && n_base + c < N_cur) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) tot += red_smem[w][r][c];
            const std::int64_t off = static_cast<std::int64_t>(t0 + r) * N_cur + (n_base + c);
            const bool out_fp32 = use_second ? OUT1_FP32 : OUT0_FP32;
            if (out_fp32) {
                static_cast<float*>(out_base)[off] = tot;
            } else {
                static_cast<__nv_bfloat16*>(out_base)[off] = __float2bfloat16_rn(tot);
            }
        }
    }
}

// ============================================================================
// 1D. Zero-Cluster 128-CTA Permutation-Invariant MMA wq_b [4096, 1280]
// + Fused RoPE + MXFP4 Quant + Weights Scale
// - 128 CTAs (1 CTA = 1 32-row MXFP4 group) = 97% of 132 SMs!
// - 16 warps/CTA = 2 row-halves (16 rows/warp) x 8 K-slices (ONLY 5 K=32 steps/warp!)
// - ZERO b_smem, ZERO __syncwarp(), ZERO Cluster, ZERO TMA, ONLY 1 __syncthreads()!
// ============================================================================

template <bool HAS_M_HI>
__global__ void __launch_bounds__(512, 1)
wqb_bf16_rope_mxfp4_quant_perm_mma_kernel(IndexerFusedWqbQuantParams qp) {
    constexpr int kK = 1280;
    constexpr int kSliceK32 = 5;  // 8 K-slices x 5 K32 steps = 40 * 32 = 1280

    const int grp_cta = static_cast<int>(blockIdx.x);  // 0..127
    const int m_tile = static_cast<int>(blockIdx.y);
    const int t0 = m_tile * 16;
    if (t0 >= qp.num_tokens) return;
    const int n_tok = min(16, qp.num_tokens - t0);

    const int head = grp_cta >> 2;
    const int grp = grp_cta & 3;
    const int row_base = grp_cta * 32;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;      // 0..15
    const int lane = tid & 31;
    const int g = lane >> 2;        // 0..7
    const int t = lane & 3;         // 0..3
    const int n_half = warp & 1;    // 0: rows 0..15, 1: rows 16..31
    const int k_slice = warp >> 1;  // 0..7

    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(qp.weight);
    const auto* w0_u4 = reinterpret_cast<const uint4*>(
        w_bf16 + static_cast<std::int64_t>(row_base + n_half * 16 + g) * kK);
    const auto* w1_u4 = reinterpret_cast<const uint4*>(
        w_bf16 + static_cast<std::int64_t>(row_base + n_half * 16 + g + 8) * kK);
    const auto* x_u4 = reinterpret_cast<const uint4*>(
        qp.qr + static_cast<std::int64_t>(t0) * qp.qr_row_stride);
    const std::int64_t x_u4_stride = qp.qr_row_stride >> 3;
    const bool valid_t0 = (g < n_tok);
    const bool valid_t1 = HAS_M_HI && (g + 8 < n_tok);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

    const int ks_begin = k_slice * kSliceK32;
#pragma unroll
    for (int s = 0; s < kSliceK32; ++s) {
        const int off_u4 = (ks_begin + s) * 4 + t;
        const uint4 w0 = ld_cs_u4(w0_u4 + off_u4);
        const uint4 w1 = ld_cs_u4(w1_u4 + off_u4);
        const uint4 x0 = valid_t0 ? __ldg(x_u4 + static_cast<std::int64_t>(g) * x_u4_stride + off_u4)
                                  : make_uint4(0u, 0u, 0u, 0u);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, x0.x, x0.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, x0.z, x0.w);
        if constexpr (HAS_M_HI) {
            const uint4 x1 = valid_t1 ? __ldg(x_u4 + static_cast<std::int64_t>(g + 8) * x_u4_stride + off_u4)
                                      : make_uint4(0u, 0u, 0u, 0u);
            mma_m16n8k16_bf16(e0, e1, e2, e3, w0.x, w1.x, w0.y, w1.y, x1.x, x1.y);
            mma_m16n8k16_bf16(e0, e1, e2, e3, w0.z, w1.z, w0.w, w1.w, x1.z, x1.w);
        }
    }

    __shared__ float red_smem[8][HAS_M_HI ? 16 : 8][33];
    const int col0 = n_half * 16 + g;
    const int col1 = col0 + 8;
    red_smem[k_slice][2 * t][col0] = d0;
    red_smem[k_slice][2 * t + 1][col0] = d1;
    red_smem[k_slice][2 * t][col1] = d2;
    red_smem[k_slice][2 * t + 1][col1] = d3;
    if constexpr (HAS_M_HI) {
        red_smem[k_slice][8 + 2 * t][col0] = e0;
        red_smem[k_slice][8 + 2 * t + 1][col0] = e1;
        red_smem[k_slice][8 + 2 * t][col1] = e2;
        red_smem[k_slice][8 + 2 * t + 1][col1] = e3;
    }
    __syncthreads();

    if (warp < n_tok) {
        const std::int64_t tok = static_cast<std::int64_t>(t0 + warp);
        float val = bf16_roundtrip(
            ((red_smem[0][warp][lane] + red_smem[1][warp][lane]) +
             (red_smem[2][warp][lane] + red_smem[3][warp][lane])) +
            ((red_smem[4][warp][lane] + red_smem[5][warp][lane]) +
             (red_smem[6][warp][lane] + red_smem[7][warp][lane])));

        if (grp >= 2) {
            const std::int64_t pos = qp.pos_is_i64 ? qp.positions_i64[tok]
                                                   : static_cast<std::int64_t>(qp.positions_i32[tok]);
            const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
            if (pos >= 0 && pos < qp.cos_sin_rows) {
                const float* cs_row = qp.cos_sin_cache + pos * qp.cos_sin_row_stride;
                const int pair_idx = (grp - 2) * 16 + (lane >> 1);
                const float c = __ldg(cs_row + pair_idx);
                const float s = __ldg(cs_row + kIdxHalfRope + pair_idx);
                val = ((lane & 1) == 0) ? bf16_roundtrip(val * c - partner * s)
                                        : bf16_roundtrip(val * c + partner * s);
            } else {
                val = 0.0f;
            }
        }

        float amax = fabsf(val);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const std::uint32_t ue8m0 = compute_ue8m0(amax);
        const float inv_scale = __uint_as_float((254u - ue8m0) << 23);
        const std::uint32_t nib = e2m1_rn(fminf(fmaxf(val * inv_scale, -kE2m1Max), kE2m1Max));

        const std::uint32_t b2 = nib | (__shfl_xor_sync(0xffffffffu, nib, 1) << 4);
        const std::uint32_t b4 = b2 | (__shfl_xor_sync(0xffffffffu, b2, 2) << 8);
        const std::uint32_t w8 = b4 | (__shfl_xor_sync(0xffffffffu, b4, 4) << 16);

        if ((lane & 7) == 0) {
            std::uint8_t* out_grp =
                qp.q_packed + tok * qp.q_packed_row_stride + head * 64 + grp * 16;
            reinterpret_cast<std::uint32_t*>(out_grp)[lane >> 3] = w8;
        }
        if (lane == 0) {
            auto* sc_bytes = reinterpret_cast<std::uint8_t*>(
                qp.q_scales + tok * qp.q_scales_row_stride + head);
            sc_bytes[grp] = static_cast<std::uint8_t>(ue8m0);
            if (grp == 0) {
                const float w = qp.weights_is_bf16
                                    ? __bfloat162float(
                                          qp.weights_in_bf16[tok * qp.weights_in_row_stride + head])
                                    : qp.weights_in_f32[tok * qp.weights_in_row_stride + head];
                qp.weights_out[tok * qp.weights_out_row_stride + head] =
                    w * qp.softmax_scale * qp.head_scale;
            }
        }
    }
}

// ============================================================================
// 2. Hopper TMA 2D + SMEMxSMEM BF16 WGMMA + Cluster DSMEM Kernel
// - EPI_MODE == 0: BF16 Linear (comp_c1 [512, 5120], comp_c2 [1024, 5120])
// - EPI_MODE == 1: Fused wq_b [4096, 1280] BF16 + RoPE + MXFP4 Q Quant + Weights Scale
// ============================================================================

template <int T_PAD, int STAGES, int CLUSTER_K, int EPI_MODE, bool ALL_IN_SMEM = false>
__global__ void __launch_bounds__(128)
tma_bf16_wgmma_cluster_kernel(
    const __grid_constant__ CUtensorMap wmap,
    const __nv_bfloat16* __restrict__ x_ptr,
    std::int64_t x_row_stride,
    int T,
    int N,
    int K,
    int chunks_per_cta,
    // EPI_MODE == 0 (BF16) or 2 (FP32) outputs:
    void* __restrict__ out_ptr,
    // EPI_MODE == 1 (fused wq_b + RoPE + MXFP4 quant) args:
    IndexerFusedWqbQuantParams qp) {
    static_assert(T_PAD == 8 || T_PAD == 16);
    static_assert(CLUSTER_K == 1 || CLUSTER_K == 2 || CLUSTER_K == 4 || CLUSTER_K == 8);
    static_assert(T_PAD % CLUSTER_K == 0);

    constexpr int kThreads = 128;
    constexpr int kBN = 64;
    constexpr int kBoxBytes = 64 * 128;   // 64 rows x 64 BF16 = 8 KiB
    constexpr int kActBytes = T_PAD * 128; // T_PAD rows x 64 BF16 = 1 or 2 KiB
    constexpr int kAccElems = T_PAD / 2;
    constexpr int kToksPerCta = T_PAD / CLUSTER_K;

    struct alignas(1024) Shared {
        std::uint8_t w[STAGES][kBoxBytes];
        std::uint8_t a[STAGES][kActBytes];
        float inbox[CLUSTER_K][kToksPerCta][kBN];
        std::uint64_t w_full[STAGES];
    };

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Shared& smem = *reinterpret_cast<Shared*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tl = lane & 3;
    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;

    const int n_tile = static_cast<int>(blockIdx.x) / CLUSTER_K;
    const int k_rank = (CLUSTER_K > 1) ? (static_cast<int>(blockIdx.x) % CLUSTER_K) : 0;
    const int m_base = static_cast<int>(blockIdx.y) * T_PAD;
    const int row_base = n_tile * kBN;
    const int k_first_bf16 = k_rank * chunks_per_cta * 64;

    if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init_cta(&smem.w_full[s], 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        const int preload = (STAGES < chunks_per_cta) ? STAGES : chunks_per_cta;
        for (int s = 0; s < preload; ++s) {
            mbarrier_arrive_expect_tx_cta(&smem.w_full[s], kBoxBytes);
            tma_load_2d_cta(smem.w[s], &wmap, &smem.w_full[s], (k_first_bf16 + s * 64) * 2, row_base);
        }
    }
    if constexpr (CLUSTER_K > 1) {
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }

    auto stage_act = [&](int stage, int k_col_bf16) {
        constexpr int kVecs = T_PAD * 8;  // 64 (T_PAD=8) or 128 (T_PAD=16) uint4s!
        if (tid < kVecs) {
            const int lt = tid >> 3;
            const int c16 = tid & 7;
            const int tok = m_base + lt;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (tok < T) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    x_ptr + static_cast<std::int64_t>(tok) * x_row_stride + k_col_bf16 + c16 * 8);
                v = __ldg(src);
            }
            *reinterpret_cast<uint4*>(smem.a[stage] + swizzle_128b(lt, c16 * 16)) = v;
        }
    };

    float acc[kAccElems];
#pragma unroll
    for (int e = 0; e < kAccElems; ++e) acc[e] = 0.0f;

    if constexpr (ALL_IN_SMEM) {
        // Zero ring-buffer refills! Stage ALL STAGES activations in parallel with TMA weight loads,
        // then issue all STAGES x 4 WGMMAs back-to-back with ZERO intermediate wait_group stalls!
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            stage_act(s, k_first_bf16 + s * 64);
        }
        __syncthreads();
        wgmma_fence_operands(acc);
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_wait_parity_cta(&smem.w_full[s], 0u);
            const std::uint32_t w_lo = make_wgmma_desc_lo_128b(smem.w[s]);
            const std::uint32_t a_lo = make_wgmma_desc_lo_128b(smem.a[s]);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const std::uint64_t wd = make_wgmma_desc_from_lo_128b(w_lo + static_cast<std::uint32_t>(ks * 2));
                const std::uint64_t ad = make_wgmma_desc_from_lo_128b(a_lo + static_cast<std::uint32_t>(ks * 2));
                if constexpr (T_PAD == 8) {
                    wgmma_bf16_acc_8(wd, ad, acc);
                } else {
                    wgmma_bf16_acc_16(wd, ad, acc);
                }
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        }
        wgmma_fence_operands(acc);
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    } else {
        // Pipelined ring buffer: preload all STAGES activation tiles while TMA fetches W,
        // keep 2 WGMMA groups in flight (wait_group 1) with only 1 barrier per stage!
        const int preload = (STAGES < chunks_per_cta) ? STAGES : chunks_per_cta;
        for (int s = 0; s < preload; ++s) {
            stage_act(s, k_first_bf16 + s * 64);
        }
        __syncthreads();

        std::uint32_t parity[STAGES];
#pragma unroll
        for (int s = 0; s < STAGES; ++s) parity[s] = 0u;

        wgmma_fence_operands(acc);
        for (int c = 0; c < chunks_per_cta; ++c) {
            const int s = c % STAGES;
            mbarrier_wait_parity_cta(&smem.w_full[s], parity[s]);
            parity[s] ^= 1u;

            const std::uint32_t w_lo = make_wgmma_desc_lo_128b(smem.w[s]);
            const std::uint32_t a_lo = make_wgmma_desc_lo_128b(smem.a[s]);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const std::uint64_t wd = make_wgmma_desc_from_lo_128b(w_lo + static_cast<std::uint32_t>(ks * 2));
                const std::uint64_t ad = make_wgmma_desc_from_lo_128b(a_lo + static_cast<std::uint32_t>(ks * 2));
                if constexpr (T_PAD == 8) {
                    wgmma_bf16_acc_8(wd, ad, acc);
                } else {
                    wgmma_bf16_acc_16(wd, ad, acc);
                }
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

            const int next_c = c + STAGES;
            if (next_c < chunks_per_cta) {
                // Wait until stage `s` is no longer read (previous group using `s` finished STAGES-1 ago,
                // wait_group 0 ensures current group finished reading `s` before overwriting `s` —
                // even better: wait_group (STAGES-1) when STAGES >= 2, actually `c` JUST submitted `s`,
                // so `next_c` reuses `s` after `STAGES` iterations — wait on `c`'s group before reusing `s`!).
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                if (tid == 0) {
                    mbarrier_arrive_expect_tx_cta(&smem.w_full[s], kBoxBytes);
                    tma_load_2d_cta(smem.w[s], &wmap, &smem.w_full[s], (k_first_bf16 + next_c * 64) * 2, row_base);
                }
                stage_act(s, k_first_bf16 + next_c * 64);
                __syncthreads();
            }
        }
        wgmma_fence_operands(acc);
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }

    if constexpr (CLUSTER_K > 1) {
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#pragma unroll
        for (int e = 0; e < kAccElems; e += 4) {
            const int tok0 = (e >> 2) * 8 + tl * 2;
            const int tok1 = tok0 + 1;
            const int owner0 = tok0 / kToksPerCta;
            const int ltok0 = tok0 - owner0 * kToksPerCta;
            const int owner1 = tok1 / kToksPerCta;
            const int ltok1 = tok1 - owner1 * kToksPerCta;
            if (m_base + tok0 < T) {
                const std::uint32_t loc0 = smem_u32(&smem.inbox[k_rank][ltok0][r0]);
                const std::uint32_t loc2 = smem_u32(&smem.inbox[k_rank][ltok0][r1]);
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc0), "r"(owner0), "f"(acc[e + 0]) : "memory");
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc2), "r"(owner0), "f"(acc[e + 2]) : "memory");
            }
            if (m_base + tok1 < T) {
                const std::uint32_t loc1 = smem_u32(&smem.inbox[k_rank][ltok1][r0]);
                const std::uint32_t loc3 = smem_u32(&smem.inbox[k_rank][ltok1][r1]);
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc1), "r"(owner1), "f"(acc[e + 1]) : "memory");
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc3), "r"(owner1), "f"(acc[e + 3]) : "memory");
            }
        }
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {
#pragma unroll
        for (int e = 0; e < kAccElems; e += 4) {
            const int tok0 = (e >> 2) * 8 + tl * 2;
            const int tok1 = tok0 + 1;
            smem.inbox[0][tok0][r0] = acc[e + 0];
            smem.inbox[0][tok0][r1] = acc[e + 2];
            smem.inbox[0][tok1][r0] = acc[e + 1];
            smem.inbox[0][tok1][r1] = acc[e + 3];
        }
        __syncthreads();
    }

    const int tok_begin = m_base + k_rank * kToksPerCta;
    const int tok_end = min(tok_begin + kToksPerCta, T);
    const int my_toks = max(0, tok_end - tok_begin);
    if (my_toks == 0) return;

    if constexpr (CLUSTER_K > 1) {
        const int total_elems = my_toks * kBN;
        for (int i = tid; i < total_elems; i += kThreads) {
            const int ltok = i >> 6;
            const int col = i & 63;
            float sum = smem.inbox[0][ltok][col];
#pragma unroll
            for (int r = 1; r < CLUSTER_K; ++r) sum += smem.inbox[r][ltok][col];
            smem.inbox[0][ltok][col] = sum;
        }
        __syncthreads();
    }

    if constexpr (EPI_MODE == 0) {
        auto* out_bf16 = static_cast<__nv_bfloat16*>(out_ptr);
        for (int ltok = warp; ltok < my_toks; ltok += 4) {
            const int tok = tok_begin + ltok;
            const float v0 = smem.inbox[0][ltok][2 * lane];
            const float v1 = smem.inbox[0][ltok][2 * lane + 1];
            *reinterpret_cast<std::uint32_t*>(
                out_bf16 + static_cast<std::int64_t>(tok) * N + row_base + 2 * lane) =
                f32x2_to_bf16x2_u32(v0, v1);
        }
    } else if constexpr (EPI_MODE == 2) {
        auto* out_f32 = static_cast<float*>(out_ptr);
        for (int ltok = warp; ltok < my_toks; ltok += 4) {
            const int tok = tok_begin + ltok;
            const float v0 = smem.inbox[0][ltok][2 * lane];
            const float v1 = smem.inbox[0][ltok][2 * lane + 1];
            *reinterpret_cast<float2*>(
                out_f32 + static_cast<std::int64_t>(tok) * N + row_base + 2 * lane) =
                make_float2(v0, v1);
        }
    } else {
        // EPI_MODE == 1: Fused RoPE + MXFP4 Q quant + weights_out scale!
        // This 64-row n_tile holds 2 consecutive 32-ch MXFP4 groups:
        // grp_global = n_tile * 2 + sub (sub in {0, 1}), head = n_tile >> 1,
        // grp = (n_tile & 1) * 2 + sub (0,1 = NoPE; 2,3 = RoPE!).
        const int head = n_tile >> 1;
        const int grp_base = (n_tile & 1) * 2;
        const int total_tasks = my_toks * 2;
        for (int task = warp; task < total_tasks; task += 4) {
            const int ltok = task >> 1;
            const int sub = task & 1;
            const int grp = grp_base + sub;
            const std::int64_t tok = static_cast<std::int64_t>(tok_begin + ltok);
            float val = bf16_roundtrip(smem.inbox[0][ltok][sub * 32 + lane]);

            if (grp >= 2) {
                const std::int64_t pos = qp.pos_is_i64 ? qp.positions_i64[tok]
                                                       : static_cast<std::int64_t>(qp.positions_i32[tok]);
                const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
                if (pos >= 0 && pos < qp.cos_sin_rows) {
                    const float* cs_row = qp.cos_sin_cache + pos * qp.cos_sin_row_stride;
                    const int pair_idx = (grp - 2) * 16 + (lane >> 1);
                    const float c = __ldg(cs_row + pair_idx);
                    const float s = __ldg(cs_row + kIdxHalfRope + pair_idx);
                    val = ((lane & 1) == 0) ? bf16_roundtrip(val * c - partner * s)
                                            : bf16_roundtrip(val * c + partner * s);
                } else {
                    val = 0.0f;
                }
            }

            float amax = fabsf(val);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const std::uint32_t ue8m0 = compute_ue8m0(amax);
            const float inv_scale = __uint_as_float((254u - ue8m0) << 23);
            const std::uint32_t nib = e2m1_rn(fminf(fmaxf(val * inv_scale, -kE2m1Max), kE2m1Max));

            const std::uint32_t b2 = nib | (__shfl_xor_sync(0xffffffffu, nib, 1) << 4);
            const std::uint32_t b4 = b2 | (__shfl_xor_sync(0xffffffffu, b2, 2) << 8);
            const std::uint32_t w8 = b4 | (__shfl_xor_sync(0xffffffffu, b4, 4) << 16);

            if ((lane & 7) == 0) {
                std::uint8_t* out_grp =
                    qp.q_packed + tok * qp.q_packed_row_stride + head * 64 + grp * 16;
                reinterpret_cast<std::uint32_t*>(out_grp)[lane >> 3] = w8;
            }
            if (lane == 0) {
                auto* sc_bytes = reinterpret_cast<std::uint8_t*>(
                    qp.q_scales + tok * qp.q_scales_row_stride + head);
                sc_bytes[grp] = static_cast<std::uint8_t>(ue8m0);
                if (grp == 0) {
                    const float w = qp.weights_is_bf16
                                        ? __bfloat162float(
                                              qp.weights_in_bf16[tok * qp.weights_in_row_stride + head])
                                        : qp.weights_in_f32[tok * qp.weights_in_row_stride + head];
                    qp.weights_out[tok * qp.weights_out_row_stride + head] =
                        w * qp.softmax_scale * qp.head_scale;
                }
            }
        }
    }
}

// ============================================================================
// 3. Hopper TMA 2D + In-CTA MXFP8 Quant + Native FP8 QGMMA Fused wq_b + RoPE + MXFP4 Quant
// ============================================================================

template <int T_PAD, int CHUNKS, int CLUSTER_K, bool SCALE_E8M0, bool BLOCK_N_GE_32>
__global__ void __launch_bounds__(128)
tma_fp8_wqb_quant_cluster_kernel(
    const __grid_constant__ CUtensorMap wmap,
    IndexerFusedWqbQuantParams qp) {
    static_assert(T_PAD == 8 || T_PAD == 16);
    static_assert(CLUSTER_K == 2 && CHUNKS == 5);  // 128 CTAs, 640 FP8 cols/CTA

    constexpr int kThreads = 128;
    constexpr int kBN = 64;
    constexpr int kBoxBytes = 64 * 128;
    constexpr int kActBytes = T_PAD * 128;
    constexpr int kAccElems = T_PAD / 2;
    constexpr int kToksPerCta = T_PAD / CLUSTER_K;
    constexpr int kWScaleRows = BLOCK_N_GE_32 ? 2 : 64;
    constexpr int kSliceBlocks = CHUNKS * 4;

    struct alignas(1024) Shared {
        std::uint8_t w[CHUNKS][kBoxBytes];
        std::uint8_t a[CHUNKS][kActBytes];
        alignas(16) std::uint32_t a_scales[CHUNKS][T_PAD];
        float w_scales[kWScaleRows][kSliceBlocks];
        float inbox[CLUSTER_K][kToksPerCta][kBN];
        std::uint64_t w_full[CHUNKS];
    };

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Shared& smem = *reinterpret_cast<Shared*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tl = lane & 3;
    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;

    const int n_tile = static_cast<int>(blockIdx.x) / CLUSTER_K;
    const int k_rank = static_cast<int>(blockIdx.x) % CLUSTER_K;
    const int m_base = static_cast<int>(blockIdx.y) * T_PAD;
    const int row_base = n_tile * kBN;
    const int k_first = k_rank * CHUNKS * 128;

    if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) mbarrier_init_cta(&smem.w_full[c], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            mbarrier_arrive_expect_tx_cta(&smem.w_full[c], kBoxBytes);
            tma_load_2d_cta(smem.w[c], &wmap, &smem.w_full[c], k_first + c * 128, row_base);
        }
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    // Preload weight scales into SMEM.
    const std::uint8_t* sc_u8 = static_cast<const std::uint8_t*>(qp.weight_scale);
    const float* sc_f32 = static_cast<const float*>(qp.weight_scale);
    for (int idx = tid; idx < kWScaleRows * kSliceBlocks; idx += kThreads) {
        const int r_idx = idx / kSliceBlocks;
        const int b_idx = idx - r_idx * kSliceBlocks;
        const int n_row = BLOCK_N_GE_32 ? (row_base + r_idx * 32) : (row_base + r_idx);
        const int k_col = k_first + b_idx * 32;
        const int s_off = (n_row >> qp.scale_bn_shift) * qp.scale_stride + (k_col >> qp.scale_bk_shift);
        smem.w_scales[r_idx][b_idx] = SCALE_E8M0 ? e8m0_to_f32(__ldg(sc_u8 + s_off)) : __ldg(sc_f32 + s_off);
    }

    // Vectorized 4-lane-per-32-block (uint4 = 8 BF16/lane -> ONLY 5 iterations!) MXFP8 quant!
    const int quad = tid >> 2;  // 0..31 (32 quads -> 32 blocks per step!)
    const int ql = tid & 3;     // 0..3 (each loads 8 BF16s = 16 B!)
    const int total_blks = CHUNKS * T_PAD * 4;
    for (int bi = quad; bi < total_blks; bi += 32) {
        const int c = bi / (T_PAD * 4);
        const int rem = bi - c * (T_PAD * 4);
        const int lt = rem >> 2;
        const int blk = rem & 3;
        const int tok = m_base + lt;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (tok < qp.num_tokens) {
            raw = __ldg(reinterpret_cast<const uint4*>(
                qp.qr + static_cast<std::int64_t>(tok) * qp.qr_row_stride + k_first + c * 128 + blk * 32 + ql * 8));
        }
        const float f0 = bf16_lo(raw.x), f1 = bf16_hi(raw.x);
        const float f2 = bf16_lo(raw.y), f3 = bf16_hi(raw.y);
        const float f4 = bf16_lo(raw.z), f5 = bf16_hi(raw.z);
        const float f6 = bf16_lo(raw.w), f7 = bf16_hi(raw.w);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                           fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float inv_sc;
        const std::uint8_t e8 = encode_mxfp8_e8m0(amax, inv_sc);
        const std::uint32_t q0 = static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f0 * inv_sc, f1 * inv_sc)) |
                                 (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f2 * inv_sc, f3 * inv_sc)) << 16);
        const std::uint32_t q1 = static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f4 * inv_sc, f5 * inv_sc)) |
                                 (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f6 * inv_sc, f7 * inv_sc)) << 16);
        const int col_b = blk * 32 + ql * 8;
        *reinterpret_cast<uint2*>(smem.a[c] + swizzle_128b(lt, col_b & ~15) + (col_b & 15)) = make_uint2(q0, q1);
        if (ql == 0) {
            reinterpret_cast<std::uint8_t*>(&smem.a_scales[c][lt])[blk] = e8;
        }
    }
    __syncthreads();

    float acc[kAccElems];
#pragma unroll
    for (int e = 0; e < kAccElems; ++e) acc[e] = 0.0f;

    auto promote_p = [&](const float (&p)[kAccElems], int c, int blk) {
        const float ws0 = smem.w_scales[BLOCK_N_GE_32 ? (r0 >> 5) : r0][c * 4 + blk];
        const float ws1 = smem.w_scales[BLOCK_N_GE_32 ? (r1 >> 5) : r1][c * 4 + blk];
#pragma unroll
        for (int e = 0; e < kAccElems; e += 4) {
            const int tok0 = (e >> 2) * 8 + tl * 2;
            const int tok1 = tok0 + 1;
            const float as0 = e8m0_to_f32(reinterpret_cast<const std::uint8_t*>(&smem.a_scales[c][tok0])[blk]);
            const float as1 = e8m0_to_f32(reinterpret_cast<const std::uint8_t*>(&smem.a_scales[c][tok1])[blk]);
            acc[e + 0] = fmaf(p[e + 0], ws0 * as0, acc[e + 0]);
            acc[e + 1] = fmaf(p[e + 1], ws0 * as1, acc[e + 1]);
            acc[e + 2] = fmaf(p[e + 2], ws1 * as0, acc[e + 2]);
            acc[e + 3] = fmaf(p[e + 3], ws1 * as1, acc[e + 3]);
        }
    };

#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        mbarrier_wait_parity_cta(&smem.w_full[c], 0u);
        const std::uint32_t w_lo = make_wgmma_desc_lo_128b(smem.w[c]);
        const std::uint32_t a_lo = make_wgmma_desc_lo_128b(smem.a[c]);
        float p0[kAccElems], p1[kAccElems], p2[kAccElems], p3[kAccElems];
        wgmma_fence_operands(p0);
        wgmma_fence_operands(p1);
        wgmma_fence_operands(p2);
        wgmma_fence_operands(p3);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        if constexpr (T_PAD == 8) {
            wgmma_e4m3_overwrite_8(make_wgmma_desc_from_lo_128b(w_lo + 0u), make_wgmma_desc_from_lo_128b(a_lo + 0u), p0);
            wgmma_e4m3_overwrite_8(make_wgmma_desc_from_lo_128b(w_lo + 2u), make_wgmma_desc_from_lo_128b(a_lo + 2u), p1);
            wgmma_e4m3_overwrite_8(make_wgmma_desc_from_lo_128b(w_lo + 4u), make_wgmma_desc_from_lo_128b(a_lo + 4u), p2);
            wgmma_e4m3_overwrite_8(make_wgmma_desc_from_lo_128b(w_lo + 6u), make_wgmma_desc_from_lo_128b(a_lo + 6u), p3);
        } else {
            wgmma_e4m3_overwrite_16(make_wgmma_desc_from_lo_128b(w_lo + 0u), make_wgmma_desc_from_lo_128b(a_lo + 0u), p0);
            wgmma_e4m3_overwrite_16(make_wgmma_desc_from_lo_128b(w_lo + 2u), make_wgmma_desc_from_lo_128b(a_lo + 2u), p1);
            wgmma_e4m3_overwrite_16(make_wgmma_desc_from_lo_128b(w_lo + 4u), make_wgmma_desc_from_lo_128b(a_lo + 4u), p2);
            wgmma_e4m3_overwrite_16(make_wgmma_desc_from_lo_128b(w_lo + 6u), make_wgmma_desc_from_lo_128b(a_lo + 6u), p3);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        wgmma_fence_operands(p0);
        wgmma_fence_operands(p1);
        wgmma_fence_operands(p2);
        wgmma_fence_operands(p3);
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        promote_p(p0, c, 0);
        promote_p(p1, c, 1);
        promote_p(p2, c, 2);
        promote_p(p3, c, 3);
    }

    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#pragma unroll
    for (int e = 0; e < kAccElems; e += 4) {
        const int tok0 = (e >> 2) * 8 + tl * 2;
        const int tok1 = tok0 + 1;
        const int owner0 = tok0 / kToksPerCta;
        const int ltok0 = tok0 - owner0 * kToksPerCta;
        const int owner1 = tok1 / kToksPerCta;
        const int ltok1 = tok1 - owner1 * kToksPerCta;
        if (m_base + tok0 < qp.num_tokens) {
            const std::uint32_t loc0 = smem_u32(&smem.inbox[k_rank][ltok0][r0]);
            const std::uint32_t loc2 = smem_u32(&smem.inbox[k_rank][ltok0][r1]);
            asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                         :: "r"(loc0), "r"(owner0), "f"(acc[e + 0]) : "memory");
            asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                         :: "r"(loc2), "r"(owner0), "f"(acc[e + 2]) : "memory");
        }
        if (m_base + tok1 < qp.num_tokens) {
            const std::uint32_t loc1 = smem_u32(&smem.inbox[k_rank][ltok1][r0]);
            const std::uint32_t loc3 = smem_u32(&smem.inbox[k_rank][ltok1][r1]);
            asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                         :: "r"(loc1), "r"(owner1), "f"(acc[e + 1]) : "memory");
            asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                         :: "r"(loc3), "r"(owner1), "f"(acc[e + 3]) : "memory");
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    const int tok_begin = m_base + k_rank * kToksPerCta;
    const int tok_end = min(tok_begin + kToksPerCta, qp.num_tokens);
    const int my_toks = max(0, tok_end - tok_begin);
    if (my_toks == 0) return;

    for (int i = tid; i < my_toks * kBN; i += kThreads) {
        const int ltok = i >> 6;
        const int col = i & 63;
        smem.inbox[0][ltok][col] += smem.inbox[1][ltok][col];
    }
    __syncthreads();

    const int head = n_tile >> 1;
    const int grp_base = (n_tile & 1) * 2;
    const int total_tasks = my_toks * 2;
    for (int task = warp; task < total_tasks; task += 4) {
        const int ltok = task >> 1;
        const int sub = task & 1;
        const int grp = grp_base + sub;
        const std::int64_t tok = static_cast<std::int64_t>(tok_begin + ltok);
        float val = bf16_roundtrip(smem.inbox[0][ltok][sub * 32 + lane]);

        if (grp >= 2) {
            const std::int64_t pos = qp.pos_is_i64 ? qp.positions_i64[tok]
                                                   : static_cast<std::int64_t>(qp.positions_i32[tok]);
            const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
            if (pos >= 0 && pos < qp.cos_sin_rows) {
                const float* cs_row = qp.cos_sin_cache + pos * qp.cos_sin_row_stride;
                const int pair_idx = (grp - 2) * 16 + (lane >> 1);
                const float c = __ldg(cs_row + pair_idx);
                const float s = __ldg(cs_row + kIdxHalfRope + pair_idx);
                val = ((lane & 1) == 0) ? bf16_roundtrip(val * c - partner * s)
                                        : bf16_roundtrip(val * c + partner * s);
            } else {
                val = 0.0f;
            }
        }

        float amax = fabsf(val);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const std::uint32_t ue8m0 = compute_ue8m0(amax);
        const float inv_scale = __uint_as_float((254u - ue8m0) << 23);
        const std::uint32_t nib = e2m1_rn(fminf(fmaxf(val * inv_scale, -kE2m1Max), kE2m1Max));

        const std::uint32_t b2 = nib | (__shfl_xor_sync(0xffffffffu, nib, 1) << 4);
        const std::uint32_t b4 = b2 | (__shfl_xor_sync(0xffffffffu, b2, 2) << 8);
        const std::uint32_t w8 = b4 | (__shfl_xor_sync(0xffffffffu, b4, 4) << 16);

        if ((lane & 7) == 0) {
            std::uint8_t* out_grp =
                qp.q_packed + tok * qp.q_packed_row_stride + head * 64 + grp * 16;
            reinterpret_cast<std::uint32_t*>(out_grp)[lane >> 3] = w8;
        }
        if (lane == 0) {
            auto* sc_bytes = reinterpret_cast<std::uint8_t*>(
                qp.q_scales + tok * qp.q_scales_row_stride + head);
            sc_bytes[grp] = static_cast<std::uint8_t>(ue8m0);
            if (grp == 0) {
                const float w = qp.weights_is_bf16
                                    ? __bfloat162float(
                                          qp.weights_in_bf16[tok * qp.weights_in_row_stride + head])
                                    : qp.weights_in_f32[tok * qp.weights_in_row_stride + head];
                qp.weights_out[tok * qp.weights_out_row_stride + head] =
                    w * qp.softmax_scale * qp.head_scale;
            }
        }
    }
}

// ============================================================================
// 4. 16-CTA Parallel Fused wk [128, 512] BF16 + Last-CTA RMSNorm + RoPE + MXFP4 Store
// ============================================================================

inline constexpr int kWkMaxMTiles = 4;  // T <= 64
__device__ float g_wk_kpre[kWkMaxMTiles][16][kIdxHeadDim];
__device__ std::uint32_t g_wk_counters[kWkMaxMTiles];

template <bool HAS_M_HI>
__global__ void __launch_bounds__(256)
indexer_wk_norm_rope_mxfp4_store_16cta_kernel(IndexerFusedWkStoreParams p) {
    const int n_tile = static_cast<int>(blockIdx.x);  // 0..15 (8 rows each -> 16 CTAs across 16 SMs!)
    const int m_tile = static_cast<int>(blockIdx.y);
    const int t0 = m_tile * 16;
    if (t0 >= p.num_tokens) return;
    const int n_tok = min(16, p.num_tokens - t0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7 (splits K=512 into 8 slices of 64 = 2 K=32 steps/warp!)
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ std::int64_t s_slot[16];
    __shared__ std::int64_t s_pos[16];
    __shared__ int s_any_active;
    if (tid == 0) s_any_active = 0;
    __syncthreads();

    if (tid < n_tok) {
        const std::int64_t tok = static_cast<std::int64_t>(t0 + tid);
        const std::int64_t slot = p.slot_is_i64 ? p.slot_mapping_i64[tok]
                                                : static_cast<std::int64_t>(p.slot_mapping_i32[tok]);
        const std::int64_t pos = p.pos_is_i64 ? p.positions_i64[tok]
                                              : static_cast<std::int64_t>(p.positions_i32[tok]);
        const std::int64_t comp_pos = (pos / p.compress_ratio) * p.compress_ratio;
        const bool active = (slot >= 0) && (pos >= 0) && (comp_pos >= 0) &&
                            (comp_pos < p.cos_sin_rows) && ((pos + 1) % p.compress_ratio == 0);
        s_slot[tid] = active ? slot : -1;
        s_pos[tid] = pos;
        if (active) s_any_active = 1;
    }
    __syncthreads();
    if (!s_any_active) return;

    __shared__ alignas(16) std::uint32_t b_smem[8][8][20];
    __shared__ float red_smem[8][16][8];

    const int n_base = n_tile * 8;
    const auto* x_u32 = reinterpret_cast<const std::uint32_t*>(p.latent + static_cast<std::int64_t>(t0) * p.latent_row_stride);
    const std::int64_t x_u32_stride = p.latent_row_stride >> 1;
    const auto* w_u4 = reinterpret_cast<const uint4*>(p.wk_weight + static_cast<std::int64_t>(n_base + g) * kIdxLatentDim);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int ks = warp + iter * 8;  // 0..15 (16 K=32 steps = 512)
        *reinterpret_cast<uint4*>(&b_smem[warp][g][t * 4]) = __ldg(w_u4 + ks * 4 + t);
        __syncwarp();
        const int ku = ks * 16;
        {
            const std::uint32_t a0 = (g < n_tok) ? __ldg(x_u32 + static_cast<std::int64_t>(g) * x_u32_stride + ku + t) : 0u;
            const std::uint32_t a2 = (g < n_tok) ? __ldg(x_u32 + static_cast<std::int64_t>(g) * x_u32_stride + ku + t + 4) : 0u;
            std::uint32_t a1 = 0u, a3 = 0u;
            if constexpr (HAS_M_HI) {
                if (g + 8 < n_tok) {
                    a1 = __ldg(x_u32 + static_cast<std::int64_t>(g + 8) * x_u32_stride + ku + t);
                    a3 = __ldg(x_u32 + static_cast<std::int64_t>(g + 8) * x_u32_stride + ku + t + 4);
                }
            }
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_smem[warp][g][t], b_smem[warp][g][t + 4]);
        }
        {
            const std::uint32_t a0 = (g < n_tok) ? __ldg(x_u32 + static_cast<std::int64_t>(g) * x_u32_stride + ku + 8 + t) : 0u;
            const std::uint32_t a2 = (g < n_tok) ? __ldg(x_u32 + static_cast<std::int64_t>(g) * x_u32_stride + ku + 8 + t + 4) : 0u;
            std::uint32_t a1 = 0u, a3 = 0u;
            if constexpr (HAS_M_HI) {
                if (g + 8 < n_tok) {
                    a1 = __ldg(x_u32 + static_cast<std::int64_t>(g + 8) * x_u32_stride + ku + 8 + t);
                    a3 = __ldg(x_u32 + static_cast<std::int64_t>(g + 8) * x_u32_stride + ku + 8 + t + 4);
                }
            }
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_smem[warp][g][t + 8], b_smem[warp][g][t + 12]);
        }
    }

    red_smem[warp][g][2 * t] = d0;
    red_smem[warp][g][2 * t + 1] = d1;
    if constexpr (HAS_M_HI) {
        red_smem[warp][g + 8][2 * t] = d2;
        red_smem[warp][g + 8][2 * t + 1] = d3;
    }
    __syncthreads();

    if (tid < 128) {
        const int r = tid >> 3;
        const int c = tid & 7;
        if (r < n_tok) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += red_smem[w][r][c];
            g_wk_kpre[m_tile][r][n_base + c] = bf16_roundtrip(tot);
        }
    }
    __threadfence();
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        const std::uint32_t prev = atomicAdd(&g_wk_counters[m_tile], 1u);
        is_last = (prev == 15u) ? 1 : 0;
        if (is_last) g_wk_counters[m_tile] = 0u;
    }
    __syncthreads();
    if (!is_last) return;

    // Last CTA runs exact RMSNorm + RoPE + MXFP4 store across up to 16 tokens (8 warps, 1-2 iters).
    float rw0, rw1, rw2, rw3;
    if (p.weight_is_bf16) {
        const uint2 rw = *reinterpret_cast<const uint2*>(p.rms_weight_bf16 + 4 * lane);
        rw0 = bf16_lo(rw.x); rw1 = bf16_hi(rw.x); rw2 = bf16_lo(rw.y); rw3 = bf16_hi(rw.y);
    } else {
        const float4 rw = *reinterpret_cast<const float4*>(p.rms_weight_f32 + 4 * lane);
        rw0 = rw.x; rw1 = rw.y; rw2 = rw.z; rw3 = rw.w;
    }

    for (int lt = warp; lt < n_tok; lt += 8) {
        const std::int64_t slot = s_slot[lt];
        if (slot < 0) continue;
        const std::int64_t pos = s_pos[lt];
        const float4 kv = *reinterpret_cast<const float4*>(&g_wk_kpre[m_tile][lt][4 * lane]);
        float v0 = kv.x, v1 = kv.y, v2 = kv.z, v3 = kv.w;

        const float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
        const float rrms = rsqrtf(warp_reduce_sum(sq) * (1.0f / static_cast<float>(kIdxHeadDim)) + p.rms_norm_eps);

        v0 = bf16_roundtrip(v0 * rrms * rw0);
        v1 = bf16_roundtrip(v1 * rrms * rw1);
        v2 = bf16_roundtrip(v2 * rrms * rw2);
        v3 = bf16_roundtrip(v3 * rrms * rw3);

        if (lane >= 16) {
            const std::int64_t comp_pos = (pos / p.compress_ratio) * p.compress_ratio;
            const float* cs_row = p.cos_sin_cache + comp_pos * p.cos_sin_row_stride;
            const int pair0 = (lane - 16) * 2;
            const float2 c01 = *reinterpret_cast<const float2*>(cs_row + pair0);
            const float2 s01 = *reinterpret_cast<const float2*>(cs_row + kIdxHalfRope + pair0);
            const float r0 = bf16_roundtrip(v0 * c01.x - v1 * s01.x);
            const float r1 = bf16_roundtrip(v1 * c01.x + v0 * s01.x);
            const float r2 = bf16_roundtrip(v2 * c01.y - v3 * s01.y);
            const float r3 = bf16_roundtrip(v3 * c01.y + v2 * s01.y);
            v0 = r0; v1 = r1; v2 = r2; v3 = r3;
        }

        const std::int64_t page_idx = slot / p.tokens_per_page;
        if (page_idx < 0 || page_idx >= p.num_pages) continue;
        const std::int64_t in_page = slot % p.tokens_per_page;
        std::uint8_t* page_ptr = p.k_cache + page_idx * p.k_page_stride_bytes;
        std::uint8_t* val_ptr = page_ptr + in_page * 64;
        std::uint8_t* scale_ptr =
            page_ptr + static_cast<std::int64_t>(p.tokens_per_page) * 64 + in_page * 4;

        const float local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        const float amax = group8_reduce_max(local_max);
        const std::uint32_t ue8m0 = compute_ue8m0(amax);
        const float inv_scale = __uint_as_float((254u - ue8m0) << 23);

        const std::uint32_t c0 = e2m1_rn(fminf(fmaxf(v0 * inv_scale, -kE2m1Max), kE2m1Max));
        const std::uint32_t c1 = e2m1_rn(fminf(fmaxf(v1 * inv_scale, -kE2m1Max), kE2m1Max));
        const std::uint32_t c2 = e2m1_rn(fminf(fmaxf(v2 * inv_scale, -kE2m1Max), kE2m1Max));
        const std::uint32_t c3 = e2m1_rn(fminf(fmaxf(v3 * inv_scale, -kE2m1Max), kE2m1Max));

        reinterpret_cast<std::uint16_t*>(val_ptr)[lane] =
            static_cast<std::uint16_t>((c0 | (c1 << 4)) | ((c2 | (c3 << 4)) << 8));

        const std::uint32_t s0 = __shfl_sync(0xffffffffu, ue8m0, 0);
        const std::uint32_t s1 = __shfl_sync(0xffffffffu, ue8m0, 8);
        const std::uint32_t s2 = __shfl_sync(0xffffffffu, ue8m0, 16);
        const std::uint32_t s3 = __shfl_sync(0xffffffffu, ue8m0, 24);
        if (lane == 0) {
            *reinterpret_cast<std::uint32_t*>(scale_ptr) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            if (p.env_valid != nullptr) {
                p.env_valid[page_idx] = 0u;
            }
        }
    }
}

// ============================================================================
// 5. High-T Hopper TMA 2D + QGMMA.E4M3 Fused wq_b + RoPE + MXFP4 Quant
//    & High-T FP8 Compressor / WeightsProj from Pre-Quantized attn_in_fp8
// ============================================================================

inline int align_up_128(int v) {
    return ((v + 127) / 128) * 128;
}

struct QrFp8ScratchState {
    std::mutex mu;
    int row_cap = 0;
    std::uint8_t* qr_fp8 = nullptr;
    std::uint32_t* qr_scales = nullptr;
    std::vector<void*> retired;
};

QrFp8ScratchState& get_qr_fp8_scratch(int dev) {
    static auto* states = new std::array<QrFp8ScratchState, 64>();
    return (*states)[dev];
}

cudaError_t ensure_qr_fp8_scratch(
    int dev, int need_rows, cudaStream_t stream,
    std::uint8_t*& out_fp8, std::uint32_t*& out_scales) {
    auto& st = get_qr_fp8_scratch(dev);
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.row_cap >= need_rows && st.qr_fp8 != nullptr && st.qr_scales != nullptr) {
        out_fp8 = st.qr_fp8;
        out_scales = st.qr_scales;
        return cudaSuccess;
    }
    if (is_proj_stream_capturing(stream)) {
        return cudaErrorStreamCaptureUnsupported;
    }
    int cap = need_rows;
    if (cap < 512) cap = 512;
    if (cap < 16384 && need_rows > 512) cap = 16384;
    cap = align_up_128(cap);
    std::uint8_t* new_fp8 = nullptr;
    std::uint32_t* new_scales = nullptr;
    cudaError_t err = cudaMalloc(&new_fp8, static_cast<std::size_t>(cap) * 1280u);
    if (err != cudaSuccess) return err;
    err = cudaMalloc(&new_scales, static_cast<std::size_t>(cap) * 10u * sizeof(std::uint32_t));
    if (err != cudaSuccess) {
        (void)cudaFree(new_fp8);
        return err;
    }
    if (st.qr_fp8 != nullptr) st.retired.push_back(st.qr_fp8);
    if (st.qr_scales != nullptr) st.retired.push_back(st.qr_scales);
    st.qr_fp8 = new_fp8;
    st.qr_scales = new_scales;
    st.row_cap = cap;
    out_fp8 = new_fp8;
    out_scales = new_scales;
    return cudaSuccess;
}

template <bool BLK128>
__global__ void __launch_bounds__(160)
quant_qr_fp8_kernel(
    const __nv_bfloat16* __restrict__ qr,
    std::int64_t qr_row_stride,
    std::uint8_t* __restrict__ qr_fp8,
    std::uint32_t* __restrict__ qr_scales,
    int T,
    int T_aligned) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T_aligned) return;
    const int tid = static_cast<int>(threadIdx.x);  // 0..159 (10 half-warps x 16 lanes)
    const int hw = tid >> 4;                        // 0..9 (K=128 chunk)
    const int hl = tid & 15;                        // 0..15 (8 BF16s per lane)

    if (tok >= T) {
        *reinterpret_cast<uint2*>(qr_fp8 + static_cast<std::size_t>(tok) * 1280u + tid * 8) =
            make_uint2(0u, 0u);
        if (hl == 0) {
            qr_scales[static_cast<std::size_t>(hw) * T_aligned + tok] = 0u;
        }
        return;
    }

    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
        qr + static_cast<std::int64_t>(tok) * qr_row_stride + tid * 8));
    const float f0 = bf16_lo(raw.x), f1 = bf16_hi(raw.x);
    const float f2 = bf16_lo(raw.y), f3 = bf16_hi(raw.y);
    const float f4 = bf16_lo(raw.z), f5 = bf16_hi(raw.z);
    const float f6 = bf16_lo(raw.w), f7 = bf16_hi(raw.w);
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
        fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));

    if constexpr (BLK128) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
        float inv_sc;
        asm("rcp.rn.f32 %0, %1;" : "=f"(inv_sc) : "f"(scale));
        const std::uint32_t q0 =
            static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f0 * inv_sc, f1 * inv_sc)) |
            (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f2 * inv_sc, f3 * inv_sc)) << 16);
        const std::uint32_t q1 =
            static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f4 * inv_sc, f5 * inv_sc)) |
            (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f6 * inv_sc, f7 * inv_sc)) << 16);
        *reinterpret_cast<uint2*>(qr_fp8 + static_cast<std::size_t>(tok) * 1280u + tid * 8) =
            make_uint2(q0, q1);
        if (hl == 0) {
            qr_scales[static_cast<std::size_t>(hw) * T_aligned + tok] = __float_as_uint(scale);
        }
    } else {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float inv_sc;
        const std::uint32_t e8 = static_cast<std::uint32_t>(encode_mxfp8_e8m0(amax, inv_sc));
        const std::uint32_t q0 =
            static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f0 * inv_sc, f1 * inv_sc)) |
            (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f2 * inv_sc, f3 * inv_sc)) << 16);
        const std::uint32_t q1 =
            static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f4 * inv_sc, f5 * inv_sc)) |
            (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f6 * inv_sc, f7 * inv_sc)) << 16);
        *reinterpret_cast<uint2*>(qr_fp8 + static_cast<std::size_t>(tok) * 1280u + tid * 8) =
            make_uint2(q0, q1);
        const int base_lane = (tid & 31) & ~15;
        const std::uint32_t e0 = __shfl_sync(0xffffffffu, e8, base_lane + 0);
        const std::uint32_t e1 = __shfl_sync(0xffffffffu, e8, base_lane + 4);
        const std::uint32_t e2 = __shfl_sync(0xffffffffu, e8, base_lane + 8);
        const std::uint32_t e3 = __shfl_sync(0xffffffffu, e8, base_lane + 12);
        if (hl == 0) {
            qr_scales[static_cast<std::size_t>(hw) * T_aligned + tok] =
                e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        }
    }
}

template <int BM, int BN, int STAGES>
struct alignas(1024) WqbHighTSmem {
    std::uint8_t a[STAGES][BM * 128];
    std::uint8_t b[STAGES][BN * 128];
    alignas(16) std::uint32_t a_scales[STAGES][BM];
    std::uint64_t full[STAGES];
    std::uint64_t empty[STAGES];
};

template <int BM, int BN, int STAGES, bool IS_E8M0, bool BLK_N_GE_32, bool ACT_BLK128>
__global__ void __launch_bounds__((1 + (BM == 128 ? 2 : 1)) * 128, 1)
tma_fp8_wqb_hight_ws_kernel(
    const __grid_constant__ CUtensorMap amap,
    const __grid_constant__ CUtensorMap bmap,
    const std::uint32_t* __restrict__ a_scales_ptr,
    IndexerFusedWqbQuantParams qp,
    int T_aligned) {
    static_assert(BM == 128 && BN == 128);
    constexpr int kNumConsWgs = 2;
    constexpr int kConsWarps = kNumConsWgs * 4;
    constexpr int kABoxes = BM / 64;
    constexpr int kBBoxes = BN / 64;
    constexpr int kBoxBytes = 64 * 128;
    constexpr int kAScaleBytes = BM * sizeof(std::uint32_t);
    constexpr int kStageTxBytes = (kABoxes + kBBoxes) * kBoxBytes + kAScaleBytes;
    constexpr int kKChunks = 10;  // K = 1280 / 128
    constexpr int kNTiles = 32;   // N = 4096 / 128 (1 head per tile!)

    using Shared = WqbHighTSmem<BM, BN, STAGES>;
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Shared& smem = *reinterpret_cast<Shared*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&amap) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"(&bmap) : "memory");
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init_cta(&smem.full[s], 1);
            mbarrier_init_cta(&smem.empty[s], kConsWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int m_tiles = (qp.num_tokens + BM - 1) / BM;
    const int total_units = m_tiles * kNTiles;
    const int num_ctas = static_cast<int>(gridDim.x);
    const int cta_id = static_cast<int>(blockIdx.x);

    if (warp < 4) {
        setmaxnreg_dec<40>();
        if (warp == 0 && lane == 0) {
            std::uint32_t fill = 0u;
            for (int unit = cta_id; unit < total_units; unit += num_ctas) {
                int m_tile = 0, n_tile = 0;
                decode_idx_unit_swizzled(unit, m_tiles, kNTiles, m_tile, n_tile);
                const int m_base = m_tile * BM;
                const int n_base = n_tile * BN;
                for (int c = 0; c < kKChunks; ++c, ++fill) {
                    const int s = static_cast<int>(fill % STAGES);
                    if (fill >= static_cast<std::uint32_t>(STAGES)) {
                        const std::uint32_t empty_par = ((fill / STAGES) - 1u) & 1u;
                        mbarrier_wait_parity_cta(&smem.empty[s], empty_par);
                    }
                    mbarrier_arrive_expect_tx_cta(&smem.full[s], kStageTxBytes);
                    const int k_col = c * 128;
#pragma unroll
                    for (int ab = 0; ab < kABoxes; ++ab) {
                        tma_load_2d_cta(smem.a[s] + ab * kBoxBytes, &amap, &smem.full[s], k_col, m_base + ab * 64);
                    }
#pragma unroll
                    for (int bb = 0; bb < kBBoxes; ++bb) {
                        tma_load_2d_cta(smem.b[s] + bb * kBoxBytes, &bmap, &smem.full[s], k_col, n_base + bb * 64);
                    }
                    tma_bulk_1d_cta(
                        smem.a_scales[s],
                        a_scales_ptr + static_cast<std::int64_t>(c) * T_aligned + m_base,
                        kAScaleBytes,
                        &smem.full[s]);
                }
            }
        }
        return;
    }

    setmaxnreg_inc<232>();
    const int cw = (warp - 4) >> 2;  // 0 or 1
    const int warp_in_wg = (warp - 4) & 3;
    const int m_wg_off = cw * 64;
    const int g = lane >> 2;
    const int tl = lane & 3;
    const int r0 = warp_in_wg * 16 + g;
    const int r1 = r0 + 8;

    auto release_stage = [&](int s) __attribute__((always_inline)) {
        if (lane == 0) {
            mbarrier_arrive_cta(&smem.empty[s]);
        }
    };

    std::uint32_t fill = 0u;
    for (int unit = cta_id; unit < total_units; unit += num_ctas) {
        int m_tile = 0, n_tile = 0;
        decode_idx_unit_swizzled(unit, m_tiles, kNTiles, m_tile, n_tile);
        const int m_base = m_tile * BM;
        const int n_base = n_tile * BN;
        const int head = n_tile;

        float acc[64];
#pragma unroll
        for (int e = 0; e < 64; ++e) acc[e] = 0.0f;

        if constexpr (ACT_BLK128) {
            // 4x hardware-accumulated m64n128k32 per K=128 chunk + p0/p1 ping-pong!
            const float* sb_f32 = static_cast<const float*>(qp.weight_scale);
            const std::uint8_t* sb_u8 = static_cast<const std::uint8_t*>(qp.weight_scale);

            auto issue_4x = [&](int s, float (&p)[64]) __attribute__((always_inline)) {
                const std::uint32_t a_lo = make_wgmma_desc_lo_128b(smem.a[s] + m_wg_off * 128);
                const std::uint32_t b_lo = make_wgmma_desc_lo_128b(smem.b[s]);
                wgmma_fence_operands(p);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                wgmma_e4m3_overwrite_128(make_wgmma_desc_from_lo_128b(a_lo + 0u), make_wgmma_desc_from_lo_128b(b_lo + 0u), p);
                wgmma_e4m3_acc_128(make_wgmma_desc_from_lo_128b(a_lo + 2u), make_wgmma_desc_from_lo_128b(b_lo + 2u), p);
                wgmma_e4m3_acc_128(make_wgmma_desc_from_lo_128b(a_lo + 4u), make_wgmma_desc_from_lo_128b(b_lo + 4u), p);
                wgmma_e4m3_acc_128(make_wgmma_desc_from_lo_128b(a_lo + 6u), make_wgmma_desc_from_lo_128b(b_lo + 6u), p);
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                wgmma_fence_operands(p);
            };

            auto load_sb = [&](int c, float (&sb)[4]) __attribute__((always_inline)) {
                if constexpr (BLK_N_GE_32) {
#pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        const int s_row = (n_base + nb * 32) >> qp.scale_bn_shift;
                        const int off = s_row * qp.scale_stride + c;
                        sb[nb] = IS_E8M0 ? e8m0_to_f32(__ldg(sb_u8 + off)) : __ldg(sb_f32 + off);
                    }
                } else {
                    (void)c; (void)sb;
                }
            };

            auto promote = [&](const float (&p)[64], float sa0, float sa1, const float (&sb)[4], int c)
                __attribute__((always_inline)) {
                if constexpr (BLK_N_GE_32) {
#pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        const float s0 = sa0 * sb[nb];
                        const float s1 = sa1 * sb[nb];
                        const int eb = nb * 16;
#pragma unroll
                        for (int e = eb; e < eb + 16; e += 4) {
                            acc[e + 0] = fmaf(p[e + 0], s0, acc[e + 0]);
                            acc[e + 1] = fmaf(p[e + 1], s0, acc[e + 1]);
                            acc[e + 2] = fmaf(p[e + 2], s1, acc[e + 2]);
                            acc[e + 3] = fmaf(p[e + 3], s1, acc[e + 3]);
                        }
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 64; e += 4) {
                        const int col0 = (e >> 2) * 8 + tl * 2;
                        const int off0 = (n_base + col0) * qp.scale_stride + c;
                        const int off1 = (n_base + col0 + 1) * qp.scale_stride + c;
                        const float w0 = IS_E8M0 ? e8m0_to_f32(__ldg(sb_u8 + off0)) : __ldg(sb_f32 + off0);
                        const float w1 = IS_E8M0 ? e8m0_to_f32(__ldg(sb_u8 + off1)) : __ldg(sb_f32 + off1);
                        acc[e + 0] = fmaf(p[e + 0], sa0 * w0, acc[e + 0]);
                        acc[e + 1] = fmaf(p[e + 1], sa0 * w1, acc[e + 1]);
                        acc[e + 2] = fmaf(p[e + 2], sa1 * w0, acc[e + 2]);
                        acc[e + 3] = fmaf(p[e + 3], sa1 * w1, acc[e + 3]);
                    }
                }
            };

            auto post_wait_split = [&]() __attribute__((always_inline)) {
                if (__builtin_expect(qp.num_tokens < 0, 0)) {
                    asm volatile("membar.cta;" ::: "memory");
                }
            };

            float p0[64];
#pragma unroll 1
            for (int c = 0; c < kKChunks; ++c, ++fill) {
                const int s = static_cast<int>(fill % STAGES);
                mbarrier_wait_parity_cta(&smem.full[s], (fill / STAGES) & 1u);
                const float sa0 = __uint_as_float(smem.a_scales[s][m_wg_off + r0]);
                const float sa1 = __uint_as_float(smem.a_scales[s][m_wg_off + r1]);
                float sb[4];
                load_sb(c, sb);
                issue_4x(s, p0);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                release_stage(s);
                post_wait_split();
                promote(p0, sa0, sa1, sb, c);
            }
        } else {
            // E8M0 block-32 path: 4 sub-blocks per K=128 chunk with p0/p1 ping-pong!
            const std::uint8_t* sb_u8 = static_cast<const std::uint8_t*>(qp.weight_scale);
            std::int64_t sb_offs[4];
            if constexpr (BLK_N_GE_32) {
#pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    sb_offs[nb] = static_cast<std::int64_t>((n_base + nb * 32) >> qp.scale_bn_shift) * qp.scale_stride;
                }
            }
            auto issue_sub = [&](std::uint32_t a_lo, std::uint32_t b_lo, std::uint32_t sub_off, float (&p)[64])
                __attribute__((always_inline)) {
                wgmma_fence_operands(p);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                wgmma_e4m3_overwrite_128(
                    make_wgmma_desc_from_lo_128b(a_lo + sub_off),
                    make_wgmma_desc_from_lo_128b(b_lo + sub_off),
                    p);
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                wgmma_fence_operands(p);
            };
            auto post_wait_split = [&]() __attribute__((always_inline)) {
                if (__builtin_expect(qp.num_tokens < 0, 0)) {
                    asm volatile("membar.cta;" ::: "memory");
                }
            };
            auto promote_e8 = [&](const float (&p)[64], std::uint32_t asc0, std::uint32_t asc1,
                                  const std::uint32_t (&sb_u)[4], int c, int sub)
                __attribute__((always_inline)) {
                const int sh = sub * 8;
                const int ea0 = static_cast<int>((asc0 >> sh) & 0xffu) - 127;
                const int ea1 = static_cast<int>((asc1 >> sh) & 0xffu) - 127;
                if constexpr (BLK_N_GE_32) {
#pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        const int eb = static_cast<int>((sb_u[nb] >> sh) & 0xffu);
                        const int e0 = ea0 + eb;
                        const int e1 = ea1 + eb;
                        const float sc0 = __uint_as_float(static_cast<std::uint32_t>(e0 > 0 ? e0 : 0) << 23);
                        const float sc1 = __uint_as_float(static_cast<std::uint32_t>(e1 > 0 ? e1 : 0) << 23);
                        const int eb_i = nb * 16;
#pragma unroll
                        for (int e = eb_i; e < eb_i + 16; e += 4) {
                            acc[e + 0] = fmaf(p[e + 0], sc0, acc[e + 0]);
                            acc[e + 1] = fmaf(p[e + 1], sc0, acc[e + 1]);
                            acc[e + 2] = fmaf(p[e + 2], sc1, acc[e + 2]);
                            acc[e + 3] = fmaf(p[e + 3], sc1, acc[e + 3]);
                        }
                    }
                } else {
                    const int koff = c * 4 + sub;
#pragma unroll
                    for (int e = 0; e < 64; e += 4) {
                        const int col0 = (e >> 2) * 8 + tl * 2;
                        const int eb0 = static_cast<int>(__ldg(sb_u8 + (n_base + col0) * qp.scale_stride + koff));
                        const int eb1 = static_cast<int>(__ldg(sb_u8 + (n_base + col0 + 1) * qp.scale_stride + koff));
                        const int e00 = ea0 + eb0, e01 = ea0 + eb1;
                        const int e10 = ea1 + eb0, e11 = ea1 + eb1;
                        acc[e + 0] = fmaf(p[e + 0], __uint_as_float(static_cast<std::uint32_t>(e00 > 0 ? e00 : 0) << 23), acc[e + 0]);
                        acc[e + 1] = fmaf(p[e + 1], __uint_as_float(static_cast<std::uint32_t>(e01 > 0 ? e01 : 0) << 23), acc[e + 1]);
                        acc[e + 2] = fmaf(p[e + 2], __uint_as_float(static_cast<std::uint32_t>(e10 > 0 ? e10 : 0) << 23), acc[e + 2]);
                        acc[e + 3] = fmaf(p[e + 3], __uint_as_float(static_cast<std::uint32_t>(e11 > 0 ? e11 : 0) << 23), acc[e + 3]);
                    }
                }
            };

            float p0[64], p1[64];
            for (int c = 0; c < kKChunks; ++c, ++fill) {
                const int s = static_cast<int>(fill % STAGES);
                mbarrier_wait_parity_cta(&smem.full[s], (fill / STAGES) & 1u);
                const std::uint32_t asc0 = smem.a_scales[s][m_wg_off + r0];
                const std::uint32_t asc1 = smem.a_scales[s][m_wg_off + r1];
                std::uint32_t sb_u[4] = {};
                if constexpr (BLK_N_GE_32) {
                    const int koff = c << 2;
#pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        sb_u[nb] = __ldg(reinterpret_cast<const std::uint32_t*>(sb_u8 + sb_offs[nb] + koff));
                    }
                }
                const std::uint32_t a_lo = make_wgmma_desc_lo_128b(smem.a[s] + m_wg_off * 128);
                const std::uint32_t b_lo = make_wgmma_desc_lo_128b(smem.b[s]);
                issue_sub(a_lo, b_lo, 0u, p0);
                issue_sub(a_lo, b_lo, 2u, p1);
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                post_wait_split();
                promote_e8(p0, asc0, asc1, sb_u, c, 0);
                issue_sub(a_lo, b_lo, 4u, p0);
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                post_wait_split();
                promote_e8(p1, asc0, asc1, sb_u, c, 1);
                issue_sub(a_lo, b_lo, 6u, p1);
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                post_wait_split();
                promote_e8(p0, asc0, asc1, sb_u, c, 2);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                release_stage(s);
                post_wait_split();
                promote_e8(p1, asc0, asc1, sb_u, c, 3);
            }
        }

        // Register-only fused Epilogue (zero SMEM staging, zero bar.sync):
        // Each 4-lane group (tl = 0..3) holds all 128 dims of 1 head for tok0 and tok1,
        // with every RoPE pair (2k, 2k+1) in the same thread's registers.
        const int base_lane = lane & ~3;
        auto emit_row_mxfp4 = [&](int row_local, int off_r) __attribute__((always_inline)) {
            const std::int64_t tok = static_cast<std::int64_t>(m_base + m_wg_off + row_local);
            const bool valid = (tok < qp.num_tokens);
            const std::int64_t pos = valid
                ? (qp.pos_is_i64 ? qp.positions_i64[tok] : static_cast<std::int64_t>(qp.positions_i32[tok]))
                : -1;
            const bool pos_ok = valid && (pos >= 0) && (pos < qp.cos_sin_rows);
            const float* cs_row = pos_ok ? (qp.cos_sin_cache + pos * qp.cos_sin_row_stride) : nullptr;
            std::uint32_t packed_sc = 0u;
            uint4 my_q4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                float v0[4], v1[4];
                float amax = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int e = grp * 16 + k * 4 + off_r;
                    float a = bf16_roundtrip(acc[e + 0]);
                    float b = bf16_roundtrip(acc[e + 1]);
                    if (grp >= 2 && valid) {
                        if (pos_ok) {
                            const int pair_idx = (grp - 2) * 16 + k * 4 + tl;
                            const float c = __ldg(cs_row + pair_idx);
                            const float s = __ldg(cs_row + kIdxHalfRope + pair_idx);
                            const float ra = bf16_roundtrip(a * c - b * s);
                            const float rb = bf16_roundtrip(b * c + a * s);
                            a = ra;
                            b = rb;
                        } else {
                            a = 0.0f;
                            b = 0.0f;
                        }
                    }
                    v0[k] = a;
                    v1[k] = b;
                    amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const std::uint32_t ue8m0 = compute_ue8m0(amax);
                const float inv_scale = __uint_as_float((254u - ue8m0) << 23);

                std::uint32_t my_4b = 0u;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const std::uint32_t n0 = e2m1_rn(fminf(fmaxf(v0[k] * inv_scale, -kE2m1Max), kE2m1Max));
                    const std::uint32_t n1 = e2m1_rn(fminf(fmaxf(v1[k] * inv_scale, -kE2m1Max), kE2m1Max));
                    my_4b |= (n0 | (n1 << 4)) << (k * 8);
                }
                const std::uint32_t bt0 = __shfl_sync(0xffffffffu, my_4b, base_lane + 0);
                const std::uint32_t bt1 = __shfl_sync(0xffffffffu, my_4b, base_lane + 1);
                const std::uint32_t bt2 = __shfl_sync(0xffffffffu, my_4b, base_lane + 2);
                const std::uint32_t bt3 = __shfl_sync(0xffffffffu, my_4b, base_lane + 3);
                if (tl == grp) {
                    const std::uint32_t t01_lo = __byte_perm(bt0, bt1, 0x5140u);
                    const std::uint32_t t23_lo = __byte_perm(bt2, bt3, 0x5140u);
                    const std::uint32_t t01_hi = __byte_perm(bt0, bt1, 0x7362u);
                    const std::uint32_t t23_hi = __byte_perm(bt2, bt3, 0x7362u);
                    my_q4.x = __byte_perm(t01_lo, t23_lo, 0x5410u);
                    my_q4.y = __byte_perm(t01_lo, t23_lo, 0x7632u);
                    my_q4.z = __byte_perm(t01_hi, t23_hi, 0x5410u);
                    my_q4.w = __byte_perm(t01_hi, t23_hi, 0x7632u);
                }
                if (tl == 0) {
                    packed_sc |= (ue8m0 << (grp * 8));
                }
            }
            if (valid) {
                std::uint8_t* out_head = qp.q_packed + tok * qp.q_packed_row_stride + head * 64;
                *reinterpret_cast<uint4*>(out_head + tl * 16) = my_q4;
                if (tl == 0) {
                    qp.q_scales[tok * qp.q_scales_row_stride + head] = packed_sc;
                    const float w = qp.weights_is_bf16
                                        ? __bfloat162float(
                                              qp.weights_in_bf16[tok * qp.weights_in_row_stride + head])
                                        : qp.weights_in_f32[tok * qp.weights_in_row_stride + head];
                    qp.weights_out[tok * qp.weights_out_row_stride + head] =
                        w * qp.softmax_scale * qp.head_scale;
                }
            }
        };
        emit_row_mxfp4(r0, 0);
        emit_row_mxfp4(r1, 2);
    }
}

template <int BM, int BN, int STAGES>
struct alignas(1024) PrequantFp8LinearSmem {
    std::uint8_t a[STAGES][BM * 128];
    std::uint8_t b[STAGES][BN * 128];
    alignas(16) std::uint32_t a_scales[STAGES][BM];
    std::uint64_t full[STAGES];
    std::uint64_t empty[STAGES];
};

template <int BM, int BN, int STAGES, bool BLK_N_GE_32, bool OUT_FP32>
__global__ void __launch_bounds__((1 + (BM == 128 ? 2 : 1)) * 128, (BM == 64 && BN == 32) ? 2 : 1)
tma_fp8_prequant_linear_ws_kernel(
    const __grid_constant__ CUtensorMap amap,
    const __grid_constant__ CUtensorMap bmap,
    IndexerFp8PrequantLinearParams p) {
    static_assert((BM == 128 && BN == 128) || (BM == 64 && BN == 32));
    constexpr int kNumConsWgs = (BM == 128) ? 2 : 1;
    constexpr int kConsWarps = kNumConsWgs * 4;
    constexpr int kABoxes = BM / 64;
    constexpr int kBBoxes = (BN >= 64) ? (BN / 64) : 1;
    constexpr int kABoxBytes = 64 * 128;
    constexpr int kBBoxBytes = (BN >= 64) ? (64 * 128) : (BN * 128);
    constexpr int kAScaleBytes = BM * sizeof(std::uint32_t);
    constexpr int kStageTxBytes = kABoxes * kABoxBytes + kBBoxes * kBBoxBytes + kAScaleBytes;
    constexpr int kAccElems = BN / 2;
    constexpr int kConsRegs = (BM == 64 && BN == 32) ? 168 : 232;

    using Shared = PrequantFp8LinearSmem<BM, BN, STAGES>;
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Shared& smem = *reinterpret_cast<Shared*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&amap) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"(&bmap) : "memory");
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init_cta(&smem.full[s], 1);
            mbarrier_init_cta(&smem.empty[s], kConsWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int m_tiles = (p.T + BM - 1) / BM;
    const int n_tiles = p.N / BN;
    const int total_units = m_tiles * n_tiles;
    const int k_chunks = p.K >> 7;
    const int num_ctas = static_cast<int>(gridDim.x);
    const int cta_id = static_cast<int>(blockIdx.x);

    if (warp < 4) {
        setmaxnreg_dec<40>();
        if (warp == 0 && lane == 0) {
            std::uint32_t fill = 0u;
            for (int unit = cta_id; unit < total_units; unit += num_ctas) {
                int m_tile = 0, n_tile = 0;
                decode_idx_unit_swizzled(unit, m_tiles, n_tiles, m_tile, n_tile);
                const int m_base = m_tile * BM;
                const int n_base = n_tile * BN;
                for (int c = 0; c < k_chunks; ++c, ++fill) {
                    const int s = static_cast<int>(fill % STAGES);
                    if (fill >= static_cast<std::uint32_t>(STAGES)) {
                        const std::uint32_t empty_par = ((fill / STAGES) - 1u) & 1u;
                        mbarrier_wait_parity_cta(&smem.empty[s], empty_par);
                    }
                    mbarrier_arrive_expect_tx_cta(&smem.full[s], kStageTxBytes);
                    const int k_col = c * 128;
#pragma unroll
                    for (int ab = 0; ab < kABoxes; ++ab) {
                        tma_load_2d_cta(smem.a[s] + ab * kABoxBytes, &amap, &smem.full[s], k_col, m_base + ab * 64);
                    }
#pragma unroll
                    for (int bb = 0; bb < kBBoxes; ++bb) {
                        tma_load_2d_cta(smem.b[s] + bb * kBBoxBytes, &bmap, &smem.full[s], k_col, n_base + bb * 64);
                    }
                    tma_bulk_1d_cta(
                        smem.a_scales[s],
                        p.x_scale + static_cast<std::int64_t>(c) * p.T_aligned + m_base,
                        kAScaleBytes,
                        &smem.full[s]);
                }
            }
        }
        return;
    }

    setmaxnreg_inc<kConsRegs>();
    const int cw = (kNumConsWgs == 2) ? ((warp - 4) >> 2) : 0;
    const int warp_in_wg = (warp - 4) & 3;
    const int m_wg_off = cw * 64;
    const int g = lane >> 2;
    const int tl = lane & 3;
    const int r0 = warp_in_wg * 16 + g;
    const int r1 = r0 + 8;

    auto release_stage = [&](int s) __attribute__((always_inline)) {
        if (lane == 0) {
            mbarrier_arrive_cta(&smem.empty[s]);
        }
    };

    std::uint32_t fill = 0u;
    for (int unit = cta_id; unit < total_units; unit += num_ctas) {
        int m_tile = 0, n_tile = 0;
        decode_idx_unit_swizzled(unit, m_tiles, n_tiles, m_tile, n_tile);
        const int m_base = m_tile * BM;
        const int n_base = n_tile * BN;

        float acc[kAccElems];
#pragma unroll
        for (int e = 0; e < kAccElems; ++e) acc[e] = 0.0f;

        auto issue_4x = [&](int s, float (&pv)[kAccElems]) __attribute__((always_inline)) {
            const std::uint32_t a_lo = make_wgmma_desc_lo_128b(smem.a[s] + m_wg_off * 128);
            const std::uint32_t b_lo = make_wgmma_desc_lo_128b(smem.b[s]);
            wgmma_fence_operands(pv);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            wgmma_e4m3_overwrite_n<BN>(make_wgmma_desc_from_lo_128b(a_lo + 0u), make_wgmma_desc_from_lo_128b(b_lo + 0u), pv);
            wgmma_e4m3_acc_n<BN>(make_wgmma_desc_from_lo_128b(a_lo + 2u), make_wgmma_desc_from_lo_128b(b_lo + 2u), pv);
            wgmma_e4m3_acc_n<BN>(make_wgmma_desc_from_lo_128b(a_lo + 4u), make_wgmma_desc_from_lo_128b(b_lo + 4u), pv);
            wgmma_e4m3_acc_n<BN>(make_wgmma_desc_from_lo_128b(a_lo + 6u), make_wgmma_desc_from_lo_128b(b_lo + 6u), pv);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            wgmma_fence_operands(pv);
        };

        constexpr int kNBlks = BN / 32;  // 4 or 1
        auto load_sb = [&](int c, float (&sb)[kNBlks]) __attribute__((always_inline)) {
            if constexpr (BLK_N_GE_32) {
#pragma unroll
                for (int nb = 0; nb < kNBlks; ++nb) {
                    const int s_row = (n_base + nb * 32) >> p.weight_bn_shift;
                    sb[nb] = __ldg(p.weight_scale + static_cast<std::int64_t>(s_row) * p.weight_scale_stride + c);
                }
            } else {
                (void)c; (void)sb;
            }
        };

        auto promote = [&](const float (&pv)[kAccElems], float sa0, float sa1, const float (&sb)[kNBlks], int c)
            __attribute__((always_inline)) {
            if constexpr (BLK_N_GE_32) {
#pragma unroll
                for (int nb = 0; nb < kNBlks; ++nb) {
                    const float s0 = sa0 * sb[nb];
                    const float s1 = sa1 * sb[nb];
                    const int eb = nb * 16;
#pragma unroll
                    for (int e = eb; e < eb + 16; e += 4) {
                        acc[e + 0] = fmaf(pv[e + 0], s0, acc[e + 0]);
                        acc[e + 1] = fmaf(pv[e + 1], s0, acc[e + 1]);
                        acc[e + 2] = fmaf(pv[e + 2], s1, acc[e + 2]);
                        acc[e + 3] = fmaf(pv[e + 3], s1, acc[e + 3]);
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < kAccElems; e += 4) {
                    const int col0 = (e >> 2) * 8 + tl * 2;
                    const float w0 = __ldg(p.weight_scale + static_cast<std::int64_t>(n_base + col0) * p.weight_scale_stride + c);
                    const float w1 = __ldg(p.weight_scale + static_cast<std::int64_t>(n_base + col0 + 1) * p.weight_scale_stride + c);
                    acc[e + 0] = fmaf(pv[e + 0], sa0 * w0, acc[e + 0]);
                    acc[e + 1] = fmaf(pv[e + 1], sa0 * w1, acc[e + 1]);
                    acc[e + 2] = fmaf(pv[e + 2], sa1 * w0, acc[e + 2]);
                    acc[e + 3] = fmaf(pv[e + 3], sa1 * w1, acc[e + 3]);
                }
            }
        };

        float p0[kAccElems], p1[kAccElems];
        int s_prev = static_cast<int>(fill % STAGES);
        mbarrier_wait_parity_cta(&smem.full[s_prev], (fill / STAGES) & 1u);
        float sa0_0 = __uint_as_float(smem.a_scales[s_prev][m_wg_off + r0]);
        float sa1_0 = __uint_as_float(smem.a_scales[s_prev][m_wg_off + r1]);
        float sb0[kNBlks];
        load_sb(0, sb0);
        issue_4x(s_prev, p0);
        ++fill;

        int c = 1;
        for (; c + 1 < k_chunks; c += 2) {
            const int s1 = static_cast<int>(fill % STAGES);
            mbarrier_wait_parity_cta(&smem.full[s1], (fill / STAGES) & 1u);
            const float sa0_1 = __uint_as_float(smem.a_scales[s1][m_wg_off + r0]);
            const float sa1_1 = __uint_as_float(smem.a_scales[s1][m_wg_off + r1]);
            float sb1[kNBlks];
            load_sb(c, sb1);
            issue_4x(s1, p1);
            ++fill;

            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            release_stage(s_prev);
            promote(p0, sa0_0, sa1_0, sb0, c - 1);

            const int s2 = static_cast<int>(fill % STAGES);
            mbarrier_wait_parity_cta(&smem.full[s2], (fill / STAGES) & 1u);
            sa0_0 = __uint_as_float(smem.a_scales[s2][m_wg_off + r0]);
            sa1_0 = __uint_as_float(smem.a_scales[s2][m_wg_off + r1]);
            load_sb(c + 1, sb0);
            issue_4x(s2, p0);
            ++fill;

            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            release_stage(s1);
            promote(p1, sa0_1, sa1_1, sb1, c);
            s_prev = s2;
        }
        if (c < k_chunks) {
            const int s1 = static_cast<int>(fill % STAGES);
            mbarrier_wait_parity_cta(&smem.full[s1], (fill / STAGES) & 1u);
            const float sa0_1 = __uint_as_float(smem.a_scales[s1][m_wg_off + r0]);
            const float sa1_1 = __uint_as_float(smem.a_scales[s1][m_wg_off + r1]);
            float sb1[kNBlks];
            load_sb(c, sb1);
            issue_4x(s1, p1);
            ++fill;

            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            release_stage(s_prev);
            promote(p0, sa0_0, sa1_0, sb0, c - 1);

            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            release_stage(s1);
            promote(p1, sa0_1, sa1_1, sb1, c);
        } else {
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            release_stage(s_prev);
            promote(p0, sa0_0, sa1_0, sb0, c - 1);
        }

        const int tok0 = m_base + m_wg_off + r0;
        const int tok1 = m_base + m_wg_off + r1;
        if constexpr (OUT_FP32) {
            auto* out_f32 = static_cast<float*>(p.out);
            if (tok0 < p.T) {
                float* row0 = out_f32 + static_cast<std::int64_t>(tok0) * p.N + n_base;
#pragma unroll
                for (int e = 0; e < kAccElems; e += 4) {
                    const int col0 = (e >> 2) * 8 + tl * 2;
                    *reinterpret_cast<float2*>(row0 + col0) = make_float2(acc[e + 0], acc[e + 1]);
                }
            }
            if (tok1 < p.T) {
                float* row1 = out_f32 + static_cast<std::int64_t>(tok1) * p.N + n_base;
#pragma unroll
                for (int e = 0; e < kAccElems; e += 4) {
                    const int col0 = (e >> 2) * 8 + tl * 2;
                    *reinterpret_cast<float2*>(row1 + col0) = make_float2(acc[e + 2], acc[e + 3]);
                }
            }
        } else {
            auto* out_bf16 = static_cast<__nv_bfloat16*>(p.out);
            if (tok0 < p.T) {
                __nv_bfloat16* row0 = out_bf16 + static_cast<std::int64_t>(tok0) * p.N + n_base;
#pragma unroll
                for (int e = 0; e < kAccElems; e += 4) {
                    const int col0 = (e >> 2) * 8 + tl * 2;
                    *reinterpret_cast<std::uint32_t*>(row0 + col0) = f32x2_to_bf16x2_u32(acc[e + 0], acc[e + 1]);
                }
            }
            if (tok1 < p.T) {
                __nv_bfloat16* row1 = out_bf16 + static_cast<std::int64_t>(tok1) * p.N + n_base;
#pragma unroll
                for (int e = 0; e < kAccElems; e += 4) {
                    const int col0 = (e >> 2) * 8 + tl * 2;
                    *reinterpret_cast<std::uint32_t*>(row1 + col0) = f32x2_to_bf16x2_u32(acc[e + 2], acc[e + 3]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
quant_bf16_weight_fp8_k128_blk32_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    std::uint8_t* __restrict__ w_fp8,
    float* __restrict__ w_scale,
    int N,
    int K) {
    const int c = static_cast<int>(blockIdx.x);      // 0 .. K/128 - 1
    const int n_blk = static_cast<int>(blockIdx.y);  // 0 .. N/32 - 1
    const int tid = static_cast<int>(threadIdx.x);   // 0..255
    const int row_in_blk = tid >> 3;                 // 0..31
    const int col16 = tid & 7;                       // 0..7 (16 elems = 2 uint4s)
    const int row = n_blk * 32 + row_in_blk;

    const std::int64_t off = static_cast<std::int64_t>(row) * K + c * 128 + col16 * 16;
    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + off));
    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + off + 8));
    const float f[16] = {
        bf16_lo(r0.x), bf16_hi(r0.x), bf16_lo(r0.y), bf16_hi(r0.y),
        bf16_lo(r0.z), bf16_hi(r0.z), bf16_lo(r0.w), bf16_hi(r0.w),
        bf16_lo(r1.x), bf16_hi(r1.x), bf16_lo(r1.y), bf16_hi(r1.y),
        bf16_lo(r1.z), bf16_hi(r1.z), bf16_lo(r1.w), bf16_hi(r1.w),
    };
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float s_wmax[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_wmax[lane] : 0.0f;
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        if (lane == 0) {
            const float sc = fmaxf(bm, 1e-10f) * (1.0f / 448.0f);
            s_wmax[0] = sc;
            w_scale[static_cast<std::int64_t>(n_blk) * (K >> 7) + c] = sc;
        }
    }
    __syncthreads();
    float inv_sc;
    asm("rcp.rn.f32 %0, %1;" : "=f"(inv_sc) : "f"(s_wmax[0]));
    uint4 out_v;
    out_v.x = static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f[0] * inv_sc, f[1] * inv_sc)) |
              (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f[2] * inv_sc, f[3] * inv_sc)) << 16);
    out_v.y = static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f[4] * inv_sc, f[5] * inv_sc)) |
              (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f[6] * inv_sc, f[7] * inv_sc)) << 16);
    out_v.z = static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f[8] * inv_sc, f[9] * inv_sc)) |
              (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f[10] * inv_sc, f[11] * inv_sc)) << 16);
    out_v.w = static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f[12] * inv_sc, f[13] * inv_sc)) |
              (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f[14] * inv_sc, f[15] * inv_sc)) << 16);
    *reinterpret_cast<uint4*>(w_fp8 + off) = out_v;
}

__global__ void __launch_bounds__(128)
quant_bf16_weight_fp8_k128_row_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    std::uint8_t* __restrict__ w_fp8,
    float* __restrict__ w_scale,
    int N,
    int K) {
    const int c = static_cast<int>(blockIdx.x);        // 0 .. K/128 - 1
    const int row0 = static_cast<int>(blockIdx.y) * 8; // 8 rows/CTA
    const int tid = static_cast<int>(threadIdx.x);     // 0..127
    const int hw = tid >> 4;                           // 0..7 (row offset)
    const int hl = tid & 15;                           // 0..15 (8 BF16s per lane)
    const int row = row0 + hw;
    if (row >= N) return;

    const std::int64_t off = static_cast<std::int64_t>(row) * K + c * 128 + hl * 8;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(w_bf16 + off));
    const float f0 = bf16_lo(raw.x), f1 = bf16_hi(raw.x);
    const float f2 = bf16_lo(raw.y), f3 = bf16_hi(raw.y);
    const float f4 = bf16_lo(raw.z), f5 = bf16_hi(raw.z);
    const float f6 = bf16_lo(raw.w), f7 = bf16_hi(raw.w);
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
        fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
    float inv_sc;
    asm("rcp.rn.f32 %0, %1;" : "=f"(inv_sc) : "f"(scale));
    const std::uint32_t q0 =
        static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f0 * inv_sc, f1 * inv_sc)) |
        (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f2 * inv_sc, f3 * inv_sc)) << 16);
    const std::uint32_t q1 =
        static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f4 * inv_sc, f5 * inv_sc)) |
        (static_cast<std::uint32_t>(cvt_f32x2_to_e4m3x2(f6 * inv_sc, f7 * inv_sc)) << 16);
    *reinterpret_cast<uint2*>(w_fp8 + off) = make_uint2(q0, q1);
    if (hl == 0) {
        w_scale[static_cast<std::int64_t>(row) * (K >> 7) + c] = scale;
    }
}

}  // namespace

cudaError_t prepare_indexer_proj_smem_attrs(cudaStream_t stream) {
    int dev = 0;
    if (const cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess) return e;
    if (dev < 0 || dev >= 64) return cudaErrorInvalidDevice;
    static std::atomic<bool> prepared[64] = {};
    if (prepared[dev].load(std::memory_order_acquire)) return cudaSuccess;
    if (is_proj_stream_capturing(stream)) return cudaSuccess;

    constexpr int kClusterK = 8;
    constexpr std::size_t kBf16Smem8_10 = 10u * (64u * 128u + 8u * 128u) + 8u * 64u * 4u + 2048u;
    constexpr std::size_t kBf16Smem16_10 = 10u * (64u * 128u + 16u * 128u) + 16u * 64u * 4u + 2048u;
    constexpr std::size_t kBf16Smem8_5 = 5u * (64u * 128u + 8u * 128u) + 8u * 64u * 4u + 2048u;
    constexpr std::size_t kBf16Smem16_5 = 5u * (64u * 128u + 16u * 128u) + 16u * 64u * 4u + 2048u;

    cudaError_t err = cudaSuccess;
    auto prep_bf16 = [&](auto epi_tag) -> cudaError_t {
        constexpr int kEpi = decltype(epi_tag)::value;
        if (auto e = ensure_proj_smem(tma_bf16_wgmma_cluster_kernel<8, 10, kClusterK, kEpi, true>, kBf16Smem8_10, stream);
            e != cudaSuccess) return e;
        if (auto e = ensure_proj_smem(tma_bf16_wgmma_cluster_kernel<16, 10, kClusterK, kEpi, true>, kBf16Smem16_10, stream);
            e != cudaSuccess) return e;
        if (auto e = ensure_proj_smem(tma_bf16_wgmma_cluster_kernel<8, 5, kClusterK, kEpi, false>, kBf16Smem8_5, stream);
            e != cudaSuccess) return e;
        return ensure_proj_smem(tma_bf16_wgmma_cluster_kernel<16, 5, kClusterK, kEpi, false>, kBf16Smem16_5, stream);
    };
    if ((err = prep_bf16(std::integral_constant<int, 0>{})) != cudaSuccess) return err;
    if ((err = prep_bf16(std::integral_constant<int, 2>{})) != cudaSuccess) return err;

    auto prep_fp8 = [&](auto e8_tag, auto blk_tag) -> cudaError_t {
        constexpr bool E8 = decltype(e8_tag)::value;
        constexpr bool BLK = decltype(blk_tag)::value;
        constexpr int kChunks = 5;
        constexpr int kFp8Cluster = 2;
        constexpr std::size_t kWScBytes = static_cast<std::size_t>(BLK ? 2 : 64) * kChunks * 16u;
        constexpr std::size_t kSmem8 =
            kChunks * (64u * 128u + 8u * 128u + 8u * 4u) + kWScBytes + 8u * 64u * 4u + 2048u;
        constexpr std::size_t kSmem16 =
            kChunks * (64u * 128u + 16u * 128u + 16u * 4u) + kWScBytes + 16u * 64u * 4u + 2048u;
        if (auto e = ensure_proj_smem(tma_fp8_wqb_quant_cluster_kernel<8, kChunks, kFp8Cluster, E8, BLK>, kSmem8, stream);
            e != cudaSuccess) return e;
        return ensure_proj_smem(tma_fp8_wqb_quant_cluster_kernel<16, kChunks, kFp8Cluster, E8, BLK>, kSmem16, stream);
    };
    if ((err = prep_fp8(std::true_type{}, std::true_type{})) != cudaSuccess) return err;
    if ((err = prep_fp8(std::true_type{}, std::false_type{})) != cudaSuccess) return err;
    if ((err = prep_fp8(std::false_type{}, std::true_type{})) != cudaSuccess) return err;

    constexpr std::size_t kWqbHtSmem = sizeof(WqbHighTSmem<128, 128, 5>);
    if ((err = ensure_proj_smem(tma_fp8_wqb_hight_ws_kernel<128, 128, 5, false, true, true>, kWqbHtSmem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_wqb_hight_ws_kernel<128, 128, 5, false, false, true>, kWqbHtSmem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_wqb_hight_ws_kernel<128, 128, 5, true, true, true>, kWqbHtSmem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_wqb_hight_ws_kernel<128, 128, 5, true, true, false>, kWqbHtSmem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_wqb_hight_ws_kernel<128, 128, 5, true, false, false>, kWqbHtSmem, stream)) != cudaSuccess) return err;

    constexpr std::size_t kLin128Smem = sizeof(PrequantFp8LinearSmem<128, 128, 5>);
    constexpr std::size_t kLin32Smem = sizeof(PrequantFp8LinearSmem<64, 32, 5>);
    if ((err = ensure_proj_smem(tma_fp8_prequant_linear_ws_kernel<128, 128, 5, true, true>, kLin128Smem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_prequant_linear_ws_kernel<128, 128, 5, true, false>, kLin128Smem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_prequant_linear_ws_kernel<128, 128, 5, false, true>, kLin128Smem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_prequant_linear_ws_kernel<128, 128, 5, false, false>, kLin128Smem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_prequant_linear_ws_kernel<64, 32, 5, true, true>, kLin32Smem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_prequant_linear_ws_kernel<64, 32, 5, true, false>, kLin32Smem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_prequant_linear_ws_kernel<64, 32, 5, false, true>, kLin32Smem, stream)) != cudaSuccess) return err;
    if ((err = ensure_proj_smem(tma_fp8_prequant_linear_ws_kernel<64, 32, 5, false, false>, kLin32Smem, stream)) != cudaSuccess) return err;

    prepared[dev].store(true, std::memory_order_release);
    return cudaSuccess;
}

cudaError_t launch_indexer_bf16_linear_small_t(const IndexerBf16LinearParams& params,
                                               cudaStream_t stream) {
    if (params.T <= 0 || params.N <= 0 || params.K <= 0) return cudaSuccess;
    if ((params.K & 31) != 0) return cudaErrorInvalidValue;
    (void)prepare_indexer_proj_smem_attrs(stream);

    // Zero-Split-K, Zero-Fence tiny-N kernels (weights_proj [32, 5120]!).
    const unsigned m_tiles_16 = static_cast<unsigned>((params.T + 15) / 16);
    if (params.N <= 64 && params.T == 1 && (params.K & 7) == 0) {
        if (params.out_fp32) {
            bf16_linear_tiny_n_nosplit_kernel<1, true><<<dim3(static_cast<unsigned>(params.N)), 320, 0, stream>>>(params);
        } else {
            bf16_linear_tiny_n_nosplit_kernel<1, false><<<dim3(static_cast<unsigned>(params.N)), 320, 0, stream>>>(params);
        }
        return cudaGetLastError();
    }
    if (params.N <= 64 && params.T <= 128) {
        const unsigned n_tiles_2 = static_cast<unsigned>((params.N + 1) / 2);
        if (params.T <= 8) {
            if (params.out_fp32) {
                bf16_linear_tiny_n_perm_mma_kernel<false, true><<<dim3(n_tiles_2, 1, 1), 512, 0, stream>>>(params);
            } else {
                bf16_linear_tiny_n_perm_mma_kernel<false, false><<<dim3(n_tiles_2, 1, 1), 512, 0, stream>>>(params);
            }
        } else {
            if (params.out_fp32) {
                bf16_linear_tiny_n_perm_mma_kernel<true, true><<<dim3(n_tiles_2, m_tiles_16, 1), 512, 0, stream>>>(params);
            } else {
                bf16_linear_tiny_n_perm_mma_kernel<true, false><<<dim3(n_tiles_2, m_tiles_16, 1), 512, 0, stream>>>(params);
            }
        }
        return cudaGetLastError();
    }
    if (params.N <= 128 && m_tiles_16 <= kWpMaxMTiles) {
        const unsigned n_tiles = static_cast<unsigned>((params.N + 7) / 8);
        if (params.T <= 8) {
            bf16_linear_tiny_n_mma_kernel<false>
                <<<dim3(n_tiles, kWpSplitK, 1), 128, 0, stream>>>(params);
        } else {
            bf16_linear_tiny_n_mma_kernel<true>
                <<<dim3(n_tiles, kWpSplitK, m_tiles_16), 128, 0, stream>>>(params);
        }
        return cudaGetLastError();
    }

    // Zero-Cluster Permutation-Invariant MMA (16 warps/CTA) for comp_c1/comp_c2 at T <= 32!
    if (params.T <= 32) {
        IndexerBf16DualLinearParams dp{};
        dp.x = params.x;
        dp.weight0 = params.weight;
        dp.out0 = params.out;
        dp.out0_fp32 = params.out_fp32;
        dp.T = params.T;
        dp.N0 = params.N;
        dp.N1 = 0;
        dp.K = params.K;
        const unsigned n_tiles = static_cast<unsigned>((params.N + 7) / 8);
        if (params.T <= 8) {
            if (params.out_fp32) bf16_linear_dual_perm_mma_kernel<false, true, false, false><<<dim3(n_tiles, 1, 1), 512, 0, stream>>>(dp);
            else bf16_linear_dual_perm_mma_kernel<false, false, false, false><<<dim3(n_tiles, 1, 1), 512, 0, stream>>>(dp);
        } else {
            if (params.out_fp32) bf16_linear_dual_perm_mma_kernel<true, true, false, false><<<dim3(n_tiles, m_tiles_16, 1), 512, 0, stream>>>(dp);
            else bf16_linear_dual_perm_mma_kernel<true, false, false, false><<<dim3(n_tiles, m_tiles_16, 1), 512, 0, stream>>>(dp);
        }
        return cudaGetLastError();
    }

    // Hopper TMA 2D + BF16 WGMMA + Cluster DSMEM (N % 64 == 0, K % 512 == 0).
    if ((params.N % 64) == 0 && (params.K % 512) == 0) {
        const CUtensorMap wmap = make_u8_tma_map(params.weight, params.N, params.K * 2, 64, 128);
        const int n_tiles = params.N / 64;
        constexpr int kClusterK = 8;
        const int chunks_per_cta = (params.K / 64) / kClusterK;
        const IndexerFusedWqbQuantParams dummy_qp{};
        auto dispatch_epi = [&](auto epi_tag) -> cudaError_t {
            constexpr int kEpi = decltype(epi_tag)::value;
            if (chunks_per_cta == 10) {
                constexpr int kStages = 10;
                if (params.T <= 8) {
                    constexpr std::size_t kSmem = kStages * (64u * 128u + 8u * 128u) + 8u * 64u * 4u + 2048u;
                    auto fn = tma_bf16_wgmma_cluster_kernel<8, kStages, kClusterK, kEpi, true>;
                    cudaError_t err = ensure_proj_smem(fn, kSmem, stream);
                    if (err != cudaSuccess) return err;
                    return launch_cluster_kernel(
                        fn, dim3(n_tiles * kClusterK, 1, 1), dim3(128, 1, 1), kSmem, stream, kClusterK,
                        wmap, params.x, static_cast<std::int64_t>(params.K), params.T, params.N, params.K,
                        chunks_per_cta, params.out, dummy_qp);
                } else {
                    constexpr std::size_t kSmem = kStages * (64u * 128u + 16u * 128u) + 16u * 64u * 4u + 2048u;
                    auto fn = tma_bf16_wgmma_cluster_kernel<16, kStages, kClusterK, kEpi, true>;
                    cudaError_t err = ensure_proj_smem(fn, kSmem, stream);
                    if (err != cudaSuccess) return err;
                    return launch_cluster_kernel(
                        fn, dim3(n_tiles * kClusterK, m_tiles_16, 1), dim3(128, 1, 1), kSmem, stream, kClusterK,
                        wmap, params.x, static_cast<std::int64_t>(params.K), params.T, params.N, params.K,
                        chunks_per_cta, params.out, dummy_qp);
                }
            }
            constexpr int kStages = 5;
            if (params.T <= 8) {
                constexpr std::size_t kSmem = kStages * (64u * 128u + 8u * 128u) + 8u * 64u * 4u + 2048u;
                auto fn = tma_bf16_wgmma_cluster_kernel<8, kStages, kClusterK, kEpi, false>;
                cudaError_t err = ensure_proj_smem(fn, kSmem, stream);
                if (err != cudaSuccess) return err;
                return launch_cluster_kernel(
                    fn, dim3(n_tiles * kClusterK, 1, 1), dim3(128, 1, 1), kSmem, stream, kClusterK,
                    wmap, params.x, static_cast<std::int64_t>(params.K), params.T, params.N, params.K,
                    chunks_per_cta, params.out, dummy_qp);
            } else {
                constexpr std::size_t kSmem = kStages * (64u * 128u + 16u * 128u) + 16u * 64u * 4u + 2048u;
                auto fn = tma_bf16_wgmma_cluster_kernel<16, kStages, kClusterK, kEpi, false>;
                cudaError_t err = ensure_proj_smem(fn, kSmem, stream);
                if (err != cudaSuccess) return err;
                return launch_cluster_kernel(
                    fn, dim3(n_tiles * kClusterK, m_tiles_16, 1), dim3(128, 1, 1), kSmem, stream, kClusterK,
                    wmap, params.x, static_cast<std::int64_t>(params.K), params.T, params.N, params.K,
                    chunks_per_cta, params.out, dummy_qp);
            }
        };
        return params.out_fp32 ? dispatch_epi(std::integral_constant<int, 2>{})
                               : dispatch_epi(std::integral_constant<int, 0>{});
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_indexer_bf16_linear_dual_small_t(const IndexerBf16DualLinearParams& params,
                                                    cudaStream_t stream) {
    if (params.T <= 0 || (params.N0 <= 0 && params.N1 <= 0) || params.K <= 0) return cudaSuccess;
    if ((params.K & 31) != 0) return cudaErrorInvalidValue;
    const unsigned n_tiles0 = static_cast<unsigned>((params.N0 + 7) / 8);
    const unsigned n_tiles1 = static_cast<unsigned>((params.N1 + 7) / 8);
    const unsigned total_tiles = n_tiles0 + n_tiles1;
    const unsigned m_tiles_16 = static_cast<unsigned>((params.T + 15) / 16);
    auto dispatch = [&](auto m_hi_tag) -> cudaError_t {
        constexpr bool kMHi = decltype(m_hi_tag)::value;
        if (!params.out0_fp32 && params.out1_fp32) {
            bf16_linear_dual_perm_mma_kernel<kMHi, false, true, true><<<dim3(total_tiles, m_tiles_16, 1), 512, 0, stream>>>(params);
        } else if (!params.out0_fp32 && !params.out1_fp32) {
            bf16_linear_dual_perm_mma_kernel<kMHi, false, false, true><<<dim3(total_tiles, m_tiles_16, 1), 512, 0, stream>>>(params);
        } else if (params.out0_fp32 && params.out1_fp32) {
            bf16_linear_dual_perm_mma_kernel<kMHi, true, true, true><<<dim3(total_tiles, m_tiles_16, 1), 512, 0, stream>>>(params);
        } else {
            bf16_linear_dual_perm_mma_kernel<kMHi, true, false, true><<<dim3(total_tiles, m_tiles_16, 1), 512, 0, stream>>>(params);
        }
        return cudaGetLastError();
    };
    if (params.T <= 8) return dispatch(std::false_type{});
    return dispatch(std::true_type{});
}

cudaError_t launch_indexer_wk_norm_rope_mxfp4_store(const IndexerFusedWkStoreParams& params,
                                                    cudaStream_t stream) {
    if (params.num_tokens <= 0) return cudaSuccess;
    const unsigned m_tiles = static_cast<unsigned>((params.num_tokens + 15) / 16);
    if (m_tiles > kWkMaxMTiles) return cudaErrorInvalidValue;
    if (params.num_tokens <= 8) {
        indexer_wk_norm_rope_mxfp4_store_16cta_kernel<false><<<dim3(16, 1), 256, 0, stream>>>(params);
    } else {
        indexer_wk_norm_rope_mxfp4_store_16cta_kernel<true><<<dim3(16, m_tiles), 256, 0, stream>>>(params);
    }
    return cudaGetLastError();
}

cudaError_t launch_indexer_wq_b_rope_mxfp4_quant(const IndexerFusedWqbQuantParams& params,
                                                 cudaStream_t stream) {
    if (params.num_tokens <= 0) return cudaSuccess;
    (void)prepare_indexer_proj_smem_attrs(stream);
    constexpr int kN = 4096;
    constexpr int kK = 1280;
    constexpr int kClusterK = 2;
    const int n_tiles = kN / 64;  // 64 -> 128 CTAs total!

    if (!params.weight_is_fp8) {
        // Zero-Cluster 128-CTA x 16-warp Permutation-Invariant MMA (ONLY 5 K=32 steps/warp!).
        const unsigned m_tiles = static_cast<unsigned>((params.num_tokens + 15) / 16);
        if (params.num_tokens <= 8) {
            wqb_bf16_rope_mxfp4_quant_perm_mma_kernel<false><<<dim3(128, 1, 1), 512, 0, stream>>>(params);
        } else {
            wqb_bf16_rope_mxfp4_quant_perm_mma_kernel<true><<<dim3(128, m_tiles, 1), 512, 0, stream>>>(params);
        }
        return cudaGetLastError();
    }

    const CUtensorMap wmap = make_u8_tma_map(params.weight, kN, kK, 64, 128);
    const bool blk_ge_32 = (params.scale_bn_shift >= 5);

    // High-T Hopper TMA 2D + QGMMA.E4M3 fused wq_b + RoPE + MXFP4 quant (T > 16).
    if (params.num_tokens > 16 && (params.scale_bk_shift == 7 || params.scale_is_e8m0)) {
        int dev = 0;
        cudaError_t err = cudaGetDevice(&dev);
        if (err != cudaSuccess) return err;
        const int t_aligned = align_up_128(params.num_tokens);
        std::uint8_t* qr_fp8 = nullptr;
        std::uint32_t* qr_scales = nullptr;
        err = ensure_qr_fp8_scratch(dev, t_aligned, stream, qr_fp8, qr_scales);
        if (err == cudaSuccess) {
            const bool act_blk128 = (params.scale_bk_shift == 7);
            if (act_blk128) {
                quant_qr_fp8_kernel<true><<<dim3(static_cast<unsigned>(t_aligned)), 160, 0, stream>>>(
                    params.qr, params.qr_row_stride, qr_fp8, qr_scales, params.num_tokens, t_aligned);
            } else {
                quant_qr_fp8_kernel<false><<<dim3(static_cast<unsigned>(t_aligned)), 160, 0, stream>>>(
                    params.qr, params.qr_row_stride, qr_fp8, qr_scales, params.num_tokens, t_aligned);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            const CUtensorMap amap = make_u8_tma_map(qr_fp8, t_aligned, kK, 64, 128);
            const int m_tiles = (params.num_tokens + 127) / 128;
            const int total_units = m_tiles * 32;
            const int num_ctas = (total_units < 132) ? total_units : 132;
            constexpr std::size_t kSmem = sizeof(WqbHighTSmem<128, 128, 5>);

            auto launch_ht = [&](auto e8_tag, auto blk_tag, auto act128_tag) -> cudaError_t {
                constexpr bool E8 = decltype(e8_tag)::value;
                constexpr bool BLK = decltype(blk_tag)::value;
                constexpr bool A128 = decltype(act128_tag)::value;
                auto fn = tma_fp8_wqb_hight_ws_kernel<128, 128, 5, E8, BLK, A128>;
                cudaError_t e = ensure_proj_smem(fn, kSmem, stream);
                if (e != cudaSuccess) return e;
                fn<<<dim3(static_cast<unsigned>(num_ctas)), dim3(384), kSmem, stream>>>(
                    amap, wmap, qr_scales, params, t_aligned);
                return cudaGetLastError();
            };

            if (act_blk128) {
                if (!params.scale_is_e8m0) {
                    return blk_ge_32 ? launch_ht(std::false_type{}, std::true_type{}, std::true_type{})
                                     : launch_ht(std::false_type{}, std::false_type{}, std::true_type{});
                }
                return launch_ht(std::true_type{}, std::true_type{}, std::true_type{});
            }
            return blk_ge_32 ? launch_ht(std::true_type{}, std::true_type{}, std::false_type{})
                             : launch_ht(std::true_type{}, std::false_type{}, std::false_type{});
        }
    }

    constexpr int kChunks = 5;
    auto launch_fp8 = [&](auto e8_tag, auto blk_tag) -> cudaError_t {
        constexpr bool E8 = decltype(e8_tag)::value;
        constexpr bool BLK = decltype(blk_tag)::value;
        constexpr std::size_t kWScBytes = static_cast<std::size_t>(BLK ? 2 : 64) * kChunks * 16u;
        if (params.num_tokens <= 8) {
            constexpr std::size_t kSmem =
                kChunks * (64u * 128u + 8u * 128u + 8u * 4u) + kWScBytes + 8u * 64u * 4u + 2048u;
            auto fn = tma_fp8_wqb_quant_cluster_kernel<8, kChunks, kClusterK, E8, BLK>;
            cudaError_t err = ensure_proj_smem(fn, kSmem, stream);
            if (err != cudaSuccess) return err;
            return launch_cluster_kernel(
                fn, dim3(n_tiles * kClusterK, 1, 1), dim3(128, 1, 1), kSmem, stream, kClusterK,
                wmap, params);
        } else {
            const unsigned m_tiles = static_cast<unsigned>((params.num_tokens + 15) / 16);
            constexpr std::size_t kSmem =
                kChunks * (64u * 128u + 16u * 128u + 16u * 4u) + kWScBytes + 16u * 64u * 4u + 2048u;
            auto fn = tma_fp8_wqb_quant_cluster_kernel<16, kChunks, kClusterK, E8, BLK>;
            cudaError_t err = ensure_proj_smem(fn, kSmem, stream);
            if (err != cudaSuccess) return err;
            return launch_cluster_kernel(
                fn, dim3(n_tiles * kClusterK, m_tiles, 1), dim3(128, 1, 1), kSmem, stream, kClusterK,
                wmap, params);
        }
    };
    if (params.scale_is_e8m0) {
        return blk_ge_32 ? launch_fp8(std::true_type{}, std::true_type{})
                         : launch_fp8(std::true_type{}, std::false_type{});
    }
    return launch_fp8(std::false_type{}, std::true_type{});
}

cudaError_t launch_indexer_fp8_linear_from_prequant(const IndexerFp8PrequantLinearParams& params,
                                                    cudaStream_t stream) {
    if (params.T <= 0 || params.N <= 0 || params.K <= 0) return cudaSuccess;
    if ((params.K % 128) != 0) return cudaErrorInvalidValue;
    (void)prepare_indexer_proj_smem_attrs(stream);

    const bool blk_ge_32 = (params.weight_bn_shift >= 5);
    const CUtensorMap amap = make_u8_tma_map(params.x_fp8, params.T, params.K, 64, 128);

    if ((params.N % 128) == 0) {
        const CUtensorMap bmap = make_u8_tma_map(params.weight_fp8, params.N, params.K, 64, 128);
        const int m_tiles = (params.T + 127) / 128;
        const int n_tiles = params.N / 128;
        const int total_units = m_tiles * n_tiles;
        const int num_ctas = (total_units < 132) ? total_units : 132;
        constexpr std::size_t kSmem = sizeof(PrequantFp8LinearSmem<128, 128, 5>);
        auto go = [&](auto blk_tag, auto fp32_tag) -> cudaError_t {
            auto fn = tma_fp8_prequant_linear_ws_kernel<
                128, 128, 5, decltype(blk_tag)::value, decltype(fp32_tag)::value>;
            cudaError_t e = ensure_proj_smem(fn, kSmem, stream);
            if (e != cudaSuccess) return e;
            fn<<<dim3(static_cast<unsigned>(num_ctas)), dim3(384), kSmem, stream>>>(amap, bmap, params);
            return cudaGetLastError();
        };
        if (blk_ge_32) {
            return params.out_fp32 ? go(std::true_type{}, std::true_type{})
                                   : go(std::true_type{}, std::false_type{});
        }
        return params.out_fp32 ? go(std::false_type{}, std::true_type{})
                               : go(std::false_type{}, std::false_type{});
    }

    if ((params.N % 32) == 0) {
        const CUtensorMap bmap = make_u8_tma_map(params.weight_fp8, params.N, params.K, 32, 128);
        const int m_tiles = (params.T + 63) / 64;
        const int n_tiles = params.N / 32;
        const int total_units = m_tiles * n_tiles;
        const int num_ctas = (total_units < 264) ? total_units : 264;
        constexpr std::size_t kSmem = sizeof(PrequantFp8LinearSmem<64, 32, 5>);
        auto go = [&](auto blk_tag, auto fp32_tag) -> cudaError_t {
            auto fn = tma_fp8_prequant_linear_ws_kernel<
                64, 32, 5, decltype(blk_tag)::value, decltype(fp32_tag)::value>;
            cudaError_t e = ensure_proj_smem(fn, kSmem, stream);
            if (e != cudaSuccess) return e;
            fn<<<dim3(static_cast<unsigned>(num_ctas)), dim3(256), kSmem, stream>>>(amap, bmap, params);
            return cudaGetLastError();
        };
        if (blk_ge_32) {
            return params.out_fp32 ? go(std::true_type{}, std::true_type{})
                                   : go(std::true_type{}, std::false_type{});
        }
        return params.out_fp32 ? go(std::false_type{}, std::true_type{})
                               : go(std::false_type{}, std::false_type{});
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_indexer_quant_bf16_weight_fp8_k128(
    const __nv_bfloat16* weight_bf16,
    std::uint8_t* weight_fp8,
    float* weight_scale,
    std::int32_t N,
    std::int32_t K,
    std::int32_t block_n,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return cudaSuccess;
    if ((K % 128) != 0) return cudaErrorInvalidValue;
    const unsigned k_blks = static_cast<unsigned>(K / 128);
    if (block_n == 32 && (N % 32) == 0) {
        quant_bf16_weight_fp8_k128_blk32_kernel<<<dim3(k_blks, static_cast<unsigned>(N / 32)), 256, 0, stream>>>(
            weight_bf16, weight_fp8, weight_scale, N, K);
        return cudaGetLastError();
    }
    if (block_n == 1) {
        quant_bf16_weight_fp8_k128_row_kernel<<<dim3(k_blks, static_cast<unsigned>((N + 7) / 8)), 128, 0, stream>>>(
            weight_bf16, weight_fp8, weight_scale, N, K);
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}

}  // namespace keel_deepseek_v41::indexer
