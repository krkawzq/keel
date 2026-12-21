#include "sparse_mla_shadow.h"
#include "sparse_mla_shadow.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace deepseek_v41::kernels::sm90a {
namespace {

using namespace sparse_mla::shadow;

int parse_env_int(const char* name, int default_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    return std::atoi(v);
}

__global__ void compute_shadow_offsets_kernel(BuildShadowKvParams p) {
    const std::uint32_t cr = p.compress_ratio > 0u ? p.compress_ratio : 1u;
    const std::uint32_t rpp = p.tokens_per_page / cr;
    std::uint32_t running = 0u;
    for (std::uint32_t r = 0u; r < p.num_requests; ++r) {
        std::uint32_t end_tok = p.committed_tokens != nullptr ? p.committed_tokens[r] : 0u;
        if (p.query_spans != nullptr) {
            const auto sp = p.query_spans[r];
            const std::uint32_t span_end = sp.first_position + sp.row_count;
            if (span_end > end_tok) end_tok = span_end;
        }
        const std::uint32_t max_page_rows =
            (p.page_counts != nullptr ? p.page_counts[r] : 0u) * rpp;
        std::uint32_t req_rows = end_tok / cr;
        if (req_rows > max_page_rows) req_rows = max_page_rows;
        std::uint32_t aligned = (req_rows + 63u) & ~63u;
        if (running >= p.cap_rows) {
            req_rows = 0u;
            aligned = 0u;
        } else if (running + aligned > p.cap_rows) {
            const std::uint32_t avail = (p.cap_rows - running) & ~63u;
            aligned = avail;
            if (req_rows > avail) req_rows = avail;
        }
        p.req_offsets[r] = running;
        p.req_lens[r] = req_rows;
        running += aligned;
    }
}

__global__ void __launch_bounds__(256) predecode_nvfp4_b1_to_fp8_shadow_kernel(BuildShadowKvParams p) {
    using Decoder = sparse_mla::rows::RowsFp8Qk<
        16, 1, sparse_mla::rows::LongCodecId::b1, sparse_mla::rows::CtxForm::bf16_raw>;

    const std::uint32_t cr = p.compress_ratio > 0u ? p.compress_ratio : 1u;
    const std::uint32_t rpp = p.tokens_per_page / cr;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const std::uint32_t warp_id = blockIdx.x * 8u + static_cast<std::uint32_t>(warp_in_cta);
    const std::uint32_t total_warps = gridDim.x * 8u;

    for (std::uint32_t r = 0u; r < p.num_requests; ++r) {
        const std::uint32_t req_off = p.req_offsets[r];
        const std::uint32_t req_len = p.req_lens[r];
        const std::uint32_t aligned = (req_len + 63u) & ~63u;
        if (aligned == 0u) continue;
        const std::uint32_t* page_ids = p.page_table + static_cast<std::size_t>(r) * p.page_table_stride_elems;
        for (std::uint32_t c = warp_id; c < aligned; c += total_warps) {
            const std::uint32_t flat_row = req_off + c;
            std::uint8_t* dst_row = p.shadow_kv + static_cast<std::size_t>(flat_row) * 512u;
            if (c < req_len) {
                const std::uint32_t p_idx = c / rpp;
                const std::uint32_t in_page = c - p_idx * rpp;
                const std::uint32_t phys_page = page_ids[p_idx];
                if (phys_page < p.latent_num_pages) {
                    const std::uint8_t* page_ptr =
                        p.latent_base + static_cast<std::size_t>(phys_page) * p.latent_page_stride_bytes;
                    const std::uint8_t* data_ptr = page_ptr + static_cast<std::size_t>(in_page) * 256u;
                    const std::uint8_t* scale_ptr =
                        page_ptr + p.latent_scale_offset_bytes + static_cast<std::size_t>(in_page) * 32u;
                    const uint2 v = *(reinterpret_cast<const uint2*>(data_ptr) + lane);
                    const unsigned re = scale_ptr[lane];
                    unsigned k_out[4];
                    float out_scale = 0.0f;
                    Decoder::decode_long_to_fp8(v.x, v.y, re, k_out, out_scale);
                    *reinterpret_cast<uint4*>(dst_row + static_cast<std::size_t>(lane) * 16u) =
                        make_uint4(k_out[0], k_out[1], k_out[2], k_out[3]);
                    if (lane == 0) p.shadow_scales[flat_row] = out_scale;
                    continue;
                }
            }
            *reinterpret_cast<uint4*>(dst_row + static_cast<std::size_t>(lane) * 16u) =
                make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) p.shadow_scales[flat_row] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(256) predecode_nvfp4_b1_to_fp16_shadow_kernel(BuildShadowKvParams p) {
    namespace cd = nvfp4_kv::codec;
    const std::uint32_t cr = p.compress_ratio > 0u ? p.compress_ratio : 1u;
    const std::uint32_t rpp = p.tokens_per_page / cr;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const std::uint32_t warp_id = blockIdx.x * 8u + static_cast<std::uint32_t>(warp_in_cta);
    const std::uint32_t total_warps = gridDim.x * 8u;

    for (std::uint32_t r = 0u; r < p.num_requests; ++r) {
        const std::uint32_t req_off = p.req_offsets[r];
        const std::uint32_t req_len = p.req_lens[r];
        const std::uint32_t aligned = (req_len + 63u) & ~63u;
        if (aligned == 0u) continue;
        const std::uint32_t* page_ids = p.page_table + static_cast<std::size_t>(r) * p.page_table_stride_elems;
        for (std::uint32_t c = warp_id; c < aligned; c += total_warps) {
            const std::uint32_t flat_row = req_off + c;
            std::uint8_t* dst_row = p.shadow_kv + static_cast<std::size_t>(flat_row) * 1024u;
            if (c < req_len) {
                const std::uint32_t p_idx = c / rpp;
                const std::uint32_t in_page = c - p_idx * rpp;
                const std::uint32_t phys_page = page_ids[p_idx];
                if (phys_page < p.latent_num_pages) {
                    const std::uint8_t* page_ptr =
                        p.latent_base + static_cast<std::size_t>(phys_page) * p.latent_page_stride_bytes;
                    const std::uint8_t* data_ptr = page_ptr + static_cast<std::size_t>(in_page) * 256u;
                    const std::uint8_t* scale_ptr =
                        page_ptr + p.latent_scale_offset_bytes + static_cast<std::size_t>(in_page) * 32u;
                    const uint2 v = *(reinterpret_cast<const uint2*>(data_ptr) + lane);
                    const unsigned re = scale_ptr[lane];
                    const unsigned s16 = sparse_mla::e4m3_scale_half2(re);
                    const unsigned s = sparse_mla::hmul2(s16, 0x54005400u);
                    unsigned lo[4], hi[4];
                    cd::decode_b1<cd::Mix::fma>(v.x, s, s, lo);
                    cd::decode_b1<cd::Mix::fma>(v.y, s, s, hi);
                    *reinterpret_cast<uint4*>(dst_row + static_cast<std::size_t>(lane) * 32u) =
                        make_uint4(lo[0], lo[1], lo[2], lo[3]);
                    *reinterpret_cast<uint4*>(dst_row + static_cast<std::size_t>(lane) * 32u + 16u) =
                        make_uint4(hi[0], hi[1], hi[2], hi[3]);
                    continue;
                }
            }
            *reinterpret_cast<uint4*>(dst_row + static_cast<std::size_t>(lane) * 32u) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_row + static_cast<std::size_t>(lane) * 32u + 16u) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

bool make_shadow_tma_map(const ShadowKvInputs& shadow, CUtensorMap& out_map) {
    if (shadow.kv == nullptr || shadow.total_rows < 64u) return false;
    if ((reinterpret_cast<std::uintptr_t>(shadow.kv) & 15u) != 0u) return false;
    std::memset(&out_map, 0, sizeof(out_map));
    if (shadow.is_fp16) {
        const cuuint64_t global_dim[2] = {512u, static_cast<cuuint64_t>(shadow.total_rows)};
        const cuuint64_t global_strides[1] = {1024u};
        const cuuint32_t box_dim[2] = {64u, 64u};
        const cuuint32_t elem_strides[2] = {1u, 1u};
        const CUresult res = cuTensorMapEncodeTiled(
            &out_map,
            CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
            2,
            const_cast<std::uint8_t*>(shadow.kv),
            global_dim,
            global_strides,
            box_dim,
            elem_strides,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        return res == CUDA_SUCCESS;
    }
    const cuuint64_t global_dim[2] = {512u, static_cast<cuuint64_t>(shadow.total_rows)};
    const cuuint64_t global_strides[1] = {512u};
    const cuuint32_t box_dim[2] = {128u, 64u};
    const cuuint32_t elem_strides[2] = {1u, 1u};
    const CUresult res = cuTensorMapEncodeTiled(
        &out_map,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        const_cast<std::uint8_t*>(shadow.kv),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS;
}

template <class Kernel>
cudaError_t configure_and_launch_shadow(
    const ShadowArguments& args,
    std::uint32_t cap,
    dim3 grid,
    cudaStream_t stream,
    bool pdl) {
    static std::mutex attr_mu;
    static std::uint32_t configured_mask = 0u;
    int dev = 0;
    const cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess) return dev_err;
    if (dev >= 0 && dev < 32 && ((configured_mask & (1u << dev)) == 0u)) {
        const std::lock_guard<std::mutex> lock(attr_mu);
        if ((configured_mask & (1u << dev)) == 0u) {
            cudaError_t err = cudaFuncSetAttribute(
                shadow_mla_kernel<Kernel>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                Kernel::kSharedBytes);
            if (err != cudaSuccess) return err;
            err = cudaFuncSetAttribute(
                shadow_mla_kernel<Kernel>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
            if (err != cudaSuccess) return err;
            configured_mask |= (1u << dev);
        }
    }

    cudaLaunchAttribute attr{};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(Kernel::kThreads);
    cfg.dynamicSmemBytes = Kernel::kSharedBytes;
    cfg.stream = stream;
    if (pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, shadow_mla_kernel<Kernel>, args, cap);
}

template <int Heads, int R, bool DenseCausal>
cudaError_t launch_rows_fp8_shadow_inst(
    const ShadowArguments& args,
    std::uint32_t cap,
    cudaStream_t stream,
    bool pdl) {
    using K = RowsFp8Shadow<Heads, R, DenseCausal>;
    const dim3 grid((cap + static_cast<std::uint32_t>(R) - 1u) / static_cast<std::uint32_t>(R) +
                    args.in.request_count);
    return configure_and_launch_shadow<K>(args, cap, grid, stream, pdl);
}

template <int Heads, int R, bool DenseCausal>
cudaError_t launch_rows_s16_shadow_inst(
    const ShadowArguments& args,
    std::uint32_t cap,
    cudaStream_t stream,
    bool pdl) {
    using K = RowsS16Shadow<Heads, R, DenseCausal>;
    const dim3 grid((cap + static_cast<std::uint32_t>(R) - 1u) / static_cast<std::uint32_t>(R) +
                    args.in.request_count);
    return configure_and_launch_shadow<K>(args, cap, grid, stream, pdl);
}

template <int Heads>
cudaError_t launch_dense_bm64_inst(
    const ShadowArguments& args,
    std::uint32_t cap,
    cudaStream_t stream,
    bool pdl) {
    using K = DenseCausalBm64Fp8Shadow<Heads>;
    const dim3 grid((cap + 63u) / 64u + args.in.request_count, static_cast<std::uint32_t>(Heads));
    return configure_and_launch_shadow<K>(args, cap, grid, stream, pdl);
}

// ============================================================================
// Per-Index-Group Gather Top-K Union NVFP4 B1 -> Flat FP16 Shadow KV
// ============================================================================

inline constexpr std::size_t kStaticUnionMaxElems = 256u * 3072u;
__device__ alignas(128) std::uint32_t g_decode_shadow_union_entries[kStaticUnionMaxElems];

struct ShadowUnionStreamTable {
    std::mutex mu;
    bool primary_bound = false;
    cudaStream_t primary_stream = nullptr;
    std::unordered_map<std::uintptr_t, std::uint32_t*> extra_bufs;
};

std::uint32_t* acquire_decode_shadow_union_buf(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        // During CUDA Graph capture, avoid shared device symbols so concurrent graph replays never alias.
        return nullptr;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    static auto* tables = new std::array<ShadowUnionStreamTable, 16>();
    auto& tbl = (*tables)[dev];
    std::lock_guard<std::mutex> lock(tbl.mu);
    if (!tbl.primary_bound) {
        tbl.primary_stream = stream;
        tbl.primary_bound = true;
    }
    if (tbl.primary_stream == stream) {
        std::uint32_t* ptr = nullptr;
        if (cudaGetSymbolAddress(reinterpret_cast<void**>(&ptr), g_decode_shadow_union_entries) == cudaSuccess) {
            return ptr;
        }
        return nullptr;
    }
    const std::uintptr_t skey = reinterpret_cast<std::uintptr_t>(stream);
    auto it = tbl.extra_bufs.find(skey);
    if (it != tbl.extra_bufs.end()) return it->second;
    std::uint32_t* ptr = nullptr;
    if (cudaMalloc(&ptr, kStaticUnionMaxElems * sizeof(std::uint32_t)) != cudaSuccess) {
        return nullptr;
    }
    tbl.extra_bufs.emplace(skey, ptr);
    return ptr;
}

template <int kMaxR>
__device__ __forceinline__ std::uint32_t build_topk_union_256(
    const GatherDecodeShadowParams& p,
    const context::QuerySpan& span,
    std::uint32_t active_rows,
    std::uint32_t* lists,
    std::uint32_t* row_scans,
    std::uint32_t* union_buf,
    int tid,
    int warp,
    int lane) {
    constexpr int kThreads = 256;
    constexpr int kWarps = 8;
    constexpr std::uint32_t kTopK = kSparseMlaTopK;  // 512
    constexpr std::uint32_t kEnd = 0xffffffffu;

    if (active_rows == 1u) {
        const std::int32_t raw_cnt = static_cast<std::int32_t>(p.topk_counts[span.row_begin]);
        const std::uint32_t cnt =
            raw_cnt > 0 ? std::min(static_cast<std::uint32_t>(raw_cnt), kTopK) : 0u;
        const std::uint32_t* src = p.topk_positions + static_cast<std::size_t>(span.row_begin) * p.topk_pos_stride;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const std::uint32_t i = static_cast<std::uint32_t>(tid + q * kThreads);
            if (i < cnt) union_buf[i] = (src[i] & 0xffffffu) | (1u << 24);
        }
        __syncthreads();
        return cnt;
    }

    std::uint32_t cnt0 = 0u;
    for (std::uint32_t r = 0u; r < active_rows; ++r) {
        const std::uint32_t grow = span.row_begin + r;
        const std::int32_t raw_cnt = static_cast<std::int32_t>(p.topk_counts[grow]);
        const std::uint32_t cnt =
            raw_cnt > 0 ? std::min(static_cast<std::uint32_t>(raw_cnt), kTopK) : 0u;
        if (r == 0u) cnt0 = cnt;
        const std::uint32_t* src = p.topk_positions + static_cast<std::size_t>(grow) * p.topk_pos_stride;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const std::uint32_t i = static_cast<std::uint32_t>(tid + q * kThreads);
            lists[r * kTopK + i] = i < cnt ? (src[i] & 0xffffffu) : kEnd;
        }
    }
    __syncthreads();

    // Row 0 owns all its valid keys directly at union_buf[0..cnt0).
    {
        const std::uint32_t x0 = lists[tid];
        const std::uint32_t x1 = lists[tid + kThreads];
        unsigned m0 = 1u;
        unsigned m1 = 1u;
        for (std::uint32_t k = 1u; k < active_rows; ++k) {
            const std::uint32_t* other = lists + k * kTopK;
            const bool hit0 = (other[tid] == x0);
            const bool hit1 = (other[tid + kThreads] == x1);
            if (hit0) m0 |= (1u << k);
            if (hit1) m1 |= (1u << k);
            if (!__all_sync(0xffffffffu, hit0 && hit1)) {
                std::uint32_t c0 = 0u, c1 = 0u;
                #pragma unroll
                for (int step = kTopK / 2; step >= 1; step >>= 1) {
                    c0 += other[c0 + step - 1] < x0 ? step : 0u;
                    c1 += other[c1 + step - 1] < x1 ? step : 0u;
                }
                if (!hit0 && other[c0] == x0) m0 |= (1u << k);
                if (!hit1 && other[c1] == x1) m1 |= (1u << k);
            }
        }
        if (static_cast<std::uint32_t>(tid) < cnt0) union_buf[tid] = x0 | (m0 << 24);
        if (static_cast<std::uint32_t>(tid + kThreads) < cnt0) union_buf[tid + kThreads] = x1 | (m1 << 24);
    }

    std::uint32_t total = cnt0;
    for (std::uint32_t r = 1u; r < active_rows; ++r) {
        const std::uint32_t* mine_list = lists + r * kTopK;
        const std::uint32_t x0 = mine_list[tid];
        const std::uint32_t x1 = mine_list[tid + kThreads];
        unsigned m0 = 1u << r;
        unsigned m1 = 1u << r;
        bool drop0 = (x0 == kEnd);
        bool drop1 = (x1 == kEnd);

        for (std::uint32_t k = 0u; k < r; ++k) {
            if (__all_sync(0xffffffffu, drop0 && drop1)) break;
            const std::uint32_t* other = lists + k * kTopK;
            if (!drop0 && other[tid] == x0) drop0 = true;
            if (!drop1 && other[tid + kThreads] == x1) drop1 = true;
            if (__all_sync(0xffffffffu, drop0 && drop1)) break;
            std::uint32_t c0 = 0u, c1 = 0u;
            #pragma unroll
            for (int step = kTopK / 2; step >= 1; step >>= 1) {
                c0 += other[c0 + step - 1] < x0 ? step : 0u;
                c1 += other[c1 + step - 1] < x1 ? step : 0u;
            }
            if (!drop0 && other[c0] == x0) drop0 = true;
            if (!drop1 && other[c1] == x1) drop1 = true;
        }
        if (!__all_sync(0xffffffffu, drop0 && drop1)) {
            for (std::uint32_t k = r + 1u; k < active_rows; ++k) {
                const std::uint32_t* other = lists + k * kTopK;
                const bool hit0 = (!drop0 && other[tid] == x0);
                const bool hit1 = (!drop1 && other[tid + kThreads] == x1);
                if (hit0) m0 |= (1u << k);
                if (hit1) m1 |= (1u << k);
                if (!__all_sync(0xffffffffu, (drop0 || hit0) && (drop1 || hit1))) {
                    std::uint32_t c0 = 0u, c1 = 0u;
                    #pragma unroll
                    for (int step = kTopK / 2; step >= 1; step >>= 1) {
                        c0 += other[c0 + step - 1] < x0 ? step : 0u;
                        c1 += other[c1 + step - 1] < x1 ? step : 0u;
                    }
                    if (!drop0 && !hit0 && other[c0] == x0) m0 |= (1u << k);
                    if (!drop1 && !hit1 && other[c1] == x1) m1 |= (1u << k);
                }
            }
        }

        const std::uint32_t mine = static_cast<std::uint32_t>(!drop0) + static_cast<std::uint32_t>(!drop1);
        std::uint32_t incl = mine;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, incl, d);
            if (lane >= d) incl += v;
        }
        std::uint32_t* rscan = row_scans + r * kWarps;
        if (lane == 31) rscan[warp] = incl;
        __syncthreads();

        std::uint32_t base = 0u, row_total = 0u;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const std::uint32_t c = rscan[w];
            if (w < warp) base += c;
            row_total += c;
        }
        std::uint32_t at = total + base + incl - mine;
        if (!drop0) union_buf[at++] = x0 | (m0 << 24);
        if (!drop1) union_buf[at] = x1 | (m1 << 24);
        total += row_total;
    }
    __syncthreads();
    return total;
}

template <bool UseWb>
__device__ __forceinline__ void store_shadow_u4(void* ptr, unsigned a, unsigned b, unsigned c, unsigned d) {
    if constexpr (UseWb) {
        asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(ptr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
    } else {
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(ptr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
    }
}

__global__ void __launch_bounds__(256) build_decode_shadow_union_kernel(
    GatherDecodeShadowParams p,
    std::uint32_t* __restrict__ union_entries_out) {
    constexpr int kWarps = 8;
    constexpr int kMaxR = 6;
    constexpr std::uint32_t kTopK = kSparseMlaTopK;

    const std::uint32_t req = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const std::uint32_t live_req =
        (p.device_requests != nullptr) ? std::min(*p.device_requests, p.num_requests) : p.num_requests;
    if (req >= live_req) return;

    auto span = p.query_spans[req];
    std::uint32_t active_rows = span.row_count;
    if (p.cap_rows > 0u) {
        const std::uint32_t live_r =
            (p.device_rows != nullptr) ? std::min(*p.device_rows, p.cap_rows) : p.cap_rows;
        if (span.row_begin >= live_r) active_rows = 0u;
        else if (active_rows > live_r - span.row_begin) active_rows = live_r - span.row_begin;
    }
    if (active_rows == 0u) {
        if (tid == 0) p.union_counts[req] = 0;
        return;
    }
    if (active_rows > static_cast<std::uint32_t>(kMaxR)) {
        if (tid == 0) p.union_counts[req] = -1;
        return;
    }

    const std::int32_t pt_row =
        (p.page_table_slot_ids != nullptr) ? p.page_table_slot_ids[req] : static_cast<std::int32_t>(req);
    const bool valid_row =
        (pt_row >= 0) &&
        (p.page_table_num_rows == 0u || static_cast<std::uint32_t>(pt_row) < p.page_table_num_rows);
    const std::uint32_t page_count = (valid_row && p.page_counts != nullptr) ? p.page_counts[req] : 0u;
    if (!valid_row || page_count == 0u) {
        if (tid == 0) p.union_counts[req] = 0;
        return;
    }

    __shared__ std::uint32_t lists[kMaxR * kTopK];       // 12 KiB
    __shared__ std::uint32_t row_scans[kMaxR * kWarps];  // 192 B
    __shared__ std::uint32_t union_buf[kMaxR * kTopK];   // 12 KiB

    const std::uint32_t nu = build_topk_union_256<kMaxR>(
        p, span, active_rows, lists, row_scans, union_buf, tid, warp, lane);
    if (nu > p.max_u) {
        if (tid == 0) p.union_counts[req] = -1;
        return;
    }
    if (tid == 0) p.union_counts[req] = static_cast<std::int32_t>(nu);
    std::uint32_t* dst = union_entries_out + static_cast<std::size_t>(req) * p.max_u;
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < nu; i += 256u) {
        dst[i] = union_buf[i];
    }
}

template <bool UseWb>
__global__ void __launch_bounds__(256) gather_decode_shadow_from_union_kernel(
    GatherDecodeShadowParams p,
    const std::uint32_t* __restrict__ union_entries_in) {
    namespace cd = nvfp4_kv::codec;
    constexpr int kWarps = 8;

    const std::uint32_t req = blockIdx.x;
    const std::uint32_t sp = blockIdx.y;
    const std::uint32_t gather_splits = gridDim.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const std::uint32_t live_req =
        (p.device_requests != nullptr) ? std::min(*p.device_requests, p.num_requests) : p.num_requests;
    if (req >= live_req) return;

    const std::int32_t nu_raw = p.union_counts[req];
    if (nu_raw <= 0) return;
    const std::uint32_t nu = static_cast<std::uint32_t>(nu_raw);

    const std::int32_t pt_row =
        (p.page_table_slot_ids != nullptr) ? p.page_table_slot_ids[req] : static_cast<std::int32_t>(req);
    const std::uint32_t page_count = (p.page_counts != nullptr) ? p.page_counts[req] : 0u;
    const std::uint32_t cr = p.compress_ratio > 0u ? p.compress_ratio : 1u;
    const std::uint32_t rpp = p.tokens_per_page / cr;
    const int rpp_shift = __ffs(rpp) - 1;
    const std::uint32_t rpp_mask = rpp - 1u;
    const std::uint32_t* page_ids =
        p.page_table + static_cast<std::size_t>(pt_row) * p.page_table_stride_elems;
    const std::uint32_t aligned = (nu + 63u) & ~63u;
    const std::uint32_t req_off = req * p.max_u;
    const std::uint32_t* u_src = union_entries_in + static_cast<std::size_t>(req_off);
    const std::uint32_t warp_global = sp * static_cast<std::uint32_t>(kWarps) + static_cast<std::uint32_t>(warp);
    const std::uint32_t total_warps = gather_splits * static_cast<std::uint32_t>(kWarps);

    constexpr int kPipe = 4;
    const std::uint32_t step = total_warps;
    for (std::uint32_t u0 = warp_global; u0 < aligned; u0 += step * kPipe) {
        uint2 raw_v[kPipe];
        unsigned raw_e[kPipe];
        std::uint8_t masks[kPipe];
        bool ok[kPipe];

        #pragma unroll
        for (int k = 0; k < kPipe; ++k) {
            const std::uint32_t u = u0 + static_cast<std::uint32_t>(k) * step;
            ok[k] = false;
            masks[k] = 0u;
            if (u < nu) {
                const std::uint32_t entry = u_src[u];
                const std::uint32_t pos = entry & 0xffffffu;
                const std::uint32_t p_idx = pos >> rpp_shift;
                const std::uint32_t phys_page = (p_idx < page_count) ? page_ids[p_idx] : 0xffffffffu;
                if (phys_page < p.latent_num_pages) {
                    const std::uint32_t in_page = pos & rpp_mask;
                    const std::uint8_t* page_ptr =
                        p.latent_base + static_cast<std::size_t>(phys_page) * p.latent_page_stride_bytes;
                    const std::uint8_t* data_ptr = page_ptr + static_cast<std::size_t>(in_page) * 256u;
                    const std::uint8_t* scale_ptr =
                        page_ptr + p.latent_scale_offset_bytes + static_cast<std::size_t>(in_page) * 32u;
                    asm("ld.global.L1::evict_first.v2.u32 {%0, %1}, [%2];"
                        : "=r"(raw_v[k].x), "=r"(raw_v[k].y)
                        : "l"(reinterpret_cast<const uint2*>(data_ptr) + lane));
                    unsigned sc;
                    asm("ld.global.L1::evict_first.u8 %0, [%1];"
                        : "=r"(sc)
                        : "l"(scale_ptr + lane));
                    raw_e[k] = sc;
                    masks[k] = static_cast<std::uint8_t>(entry >> 24);
                    ok[k] = true;
                }
            }
        }

        #pragma unroll
        for (int k = 0; k < kPipe; ++k) {
            const std::uint32_t u = u0 + static_cast<std::uint32_t>(k) * step;
            if (u >= aligned) break;
            const std::uint32_t flat_row = req_off + u;
            std::uint8_t* dst_row = p.shadow_kv + static_cast<std::size_t>(flat_row) * 1024u;
            if (ok[k]) {
                const unsigned s16 = sparse_mla::e4m3_scale_half2(raw_e[k]);
                const unsigned s = sparse_mla::hmul2(s16, 0x54005400u);
                unsigned lo[4], hi[4];
                cd::decode_b1<cd::Mix::fma>(raw_v[k].x, s, s, lo);
                cd::decode_b1<cd::Mix::fma>(raw_v[k].y, s, s, hi);
                store_shadow_u4<UseWb>(dst_row + static_cast<std::size_t>(lane) * 32u, lo[0], lo[1], lo[2], lo[3]);
                store_shadow_u4<UseWb>(dst_row + static_cast<std::size_t>(lane) * 32u + 16u, hi[0], hi[1], hi[2], hi[3]);
                if (lane == 0) p.union_masks[flat_row] = masks[k];
            } else {
                store_shadow_u4<UseWb>(dst_row + static_cast<std::size_t>(lane) * 32u, 0u, 0u, 0u, 0u);
                store_shadow_u4<UseWb>(dst_row + static_cast<std::size_t>(lane) * 32u + 16u, 0u, 0u, 0u, 0u);
                if (lane == 0) p.union_masks[flat_row] = 0u;
            }
        }
    }
}

template <bool UseWb>
__global__ void __launch_bounds__(256) gather_topk_union_nvfp4_to_fp16_kernel(
    GatherDecodeShadowParams p) {
    namespace cd = nvfp4_kv::codec;
    constexpr int kWarps = 8;
    constexpr int kMaxR = 6;
    constexpr std::uint32_t kTopK = kSparseMlaTopK;  // 512

    const std::uint32_t req = blockIdx.x;
    const std::uint32_t sp = blockIdx.y;
    const std::uint32_t gather_splits = gridDim.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const std::uint32_t live_req =
        (p.device_requests != nullptr) ? std::min(*p.device_requests, p.num_requests) : p.num_requests;
    if (req >= live_req) return;

    auto span = p.query_spans[req];
    std::uint32_t active_rows = span.row_count;
    if (p.cap_rows > 0u) {
        const std::uint32_t live_r =
            (p.device_rows != nullptr) ? std::min(*p.device_rows, p.cap_rows) : p.cap_rows;
        if (span.row_begin >= live_r) {
            active_rows = 0u;
        } else if (active_rows > live_r - span.row_begin) {
            active_rows = live_r - span.row_begin;
        }
    }
    if (active_rows == 0u) {
        if (sp == 0u && tid == 0) p.union_counts[req] = 0;
        return;
    }
    if (active_rows > static_cast<std::uint32_t>(kMaxR)) {
        if (sp == 0u && tid == 0) p.union_counts[req] = -1;
        return;
    }

    const std::int32_t pt_row =
        (p.page_table_slot_ids != nullptr) ? p.page_table_slot_ids[req] : static_cast<std::int32_t>(req);
    const bool valid_row =
        (pt_row >= 0) &&
        (p.page_table_num_rows == 0u || static_cast<std::uint32_t>(pt_row) < p.page_table_num_rows);
    const std::uint32_t page_count = (valid_row && p.page_counts != nullptr) ? p.page_counts[req] : 0u;
    if (!valid_row || page_count == 0u) {
        if (sp == 0u && tid == 0) p.union_counts[req] = 0;
        return;
    }

    __shared__ std::uint32_t lists[kMaxR * kTopK];       // 12 KiB
    __shared__ std::uint32_t row_scans[kMaxR * kWarps];  // 192 B
    __shared__ std::uint32_t union_buf[kMaxR * kTopK];   // 12 KiB

    const std::uint32_t nu = build_topk_union_256<kMaxR>(
        p, span, active_rows, lists, row_scans, union_buf, tid, warp, lane);

    if (nu > p.max_u) {
        if (sp == 0u && tid == 0) p.union_counts[req] = -1;
        return;
    }
    if (sp == 0u && tid == 0) p.union_counts[req] = static_cast<std::int32_t>(nu);
    if (nu == 0u) return;

    const std::uint32_t cr = p.compress_ratio > 0u ? p.compress_ratio : 1u;
    const std::uint32_t rpp = p.tokens_per_page / cr;
    const int rpp_shift = __ffs(rpp) - 1;
    const std::uint32_t rpp_mask = rpp - 1u;
    const std::uint32_t* page_ids =
        p.page_table + static_cast<std::size_t>(pt_row) * p.page_table_stride_elems;
    const std::uint32_t aligned = (nu + 63u) & ~63u;
    const std::uint32_t req_off = req * p.max_u;
    const std::uint32_t warp_global = sp * static_cast<std::uint32_t>(kWarps) + static_cast<std::uint32_t>(warp);
    const std::uint32_t total_warps = gather_splits * static_cast<std::uint32_t>(kWarps);

    // 4-key-ahead software-pipelined gather (4x MLP per warp -> hides cold HBM latency).
    constexpr int kPipe = 4;
    const std::uint32_t step = total_warps;
    for (std::uint32_t u0 = warp_global; u0 < aligned; u0 += step * kPipe) {
        uint2 raw_v[kPipe];
        unsigned raw_e[kPipe];
        std::uint8_t masks[kPipe];
        bool ok[kPipe];

        #pragma unroll
        for (int k = 0; k < kPipe; ++k) {
            const std::uint32_t u = u0 + static_cast<std::uint32_t>(k) * step;
            ok[k] = false;
            masks[k] = 0u;
            if (u < nu) {
                const std::uint32_t entry = union_buf[u];
                const std::uint32_t pos = entry & 0xffffffu;
                const std::uint32_t p_idx = pos >> rpp_shift;
                const std::uint32_t phys_page = (p_idx < page_count) ? page_ids[p_idx] : 0xffffffffu;
                if (phys_page < p.latent_num_pages) {
                    const std::uint32_t in_page = pos & rpp_mask;
                    const std::uint8_t* page_ptr =
                        p.latent_base + static_cast<std::size_t>(phys_page) * p.latent_page_stride_bytes;
                    const std::uint8_t* data_ptr = page_ptr + static_cast<std::size_t>(in_page) * 256u;
                    const std::uint8_t* scale_ptr =
                        page_ptr + p.latent_scale_offset_bytes + static_cast<std::size_t>(in_page) * 32u;
                    asm("ld.global.L1::evict_first.v2.u32 {%0, %1}, [%2];"
                        : "=r"(raw_v[k].x), "=r"(raw_v[k].y)
                        : "l"(reinterpret_cast<const uint2*>(data_ptr) + lane));
                    unsigned sc;
                    asm("ld.global.L1::evict_first.u8 %0, [%1];"
                        : "=r"(sc)
                        : "l"(scale_ptr + lane));
                    raw_e[k] = sc;
                    masks[k] = static_cast<std::uint8_t>(entry >> 24);
                    ok[k] = true;
                }
            }
        }

        #pragma unroll
        for (int k = 0; k < kPipe; ++k) {
            const std::uint32_t u = u0 + static_cast<std::uint32_t>(k) * step;
            if (u >= aligned) break;
            const std::uint32_t flat_row = req_off + u;
            std::uint8_t* dst_row = p.shadow_kv + static_cast<std::size_t>(flat_row) * 1024u;
            if (ok[k]) {
                const unsigned s16 = sparse_mla::e4m3_scale_half2(raw_e[k]);
                const unsigned s = sparse_mla::hmul2(s16, 0x54005400u);
                unsigned lo[4], hi[4];
                cd::decode_b1<cd::Mix::fma>(raw_v[k].x, s, s, lo);
                cd::decode_b1<cd::Mix::fma>(raw_v[k].y, s, s, hi);
                store_shadow_u4<UseWb>(dst_row + static_cast<std::size_t>(lane) * 32u, lo[0], lo[1], lo[2], lo[3]);
                store_shadow_u4<UseWb>(dst_row + static_cast<std::size_t>(lane) * 32u + 16u, hi[0], hi[1], hi[2], hi[3]);
                if (lane == 0) p.union_masks[flat_row] = masks[k];
            } else {
                store_shadow_u4<UseWb>(dst_row + static_cast<std::size_t>(lane) * 32u, 0u, 0u, 0u, 0u);
                store_shadow_u4<UseWb>(dst_row + static_cast<std::size_t>(lane) * 32u + 16u, 0u, 0u, 0u, 0u);
                if (lane == 0) p.union_masks[flat_row] = 0u;
            }
        }
    }
}

bool make_decode_shadow_tma_map(const DecodeShadowKvInputs& shadow, CUtensorMap& out_map) {
    if (shadow.kv == nullptr || shadow.total_rows < 64u) return false;
    if ((reinterpret_cast<std::uintptr_t>(shadow.kv) & 15u) != 0u) return false;
    std::memset(&out_map, 0, sizeof(out_map));
    const cuuint64_t global_dim[2] = {512u, static_cast<cuuint64_t>(shadow.total_rows)};
    const cuuint64_t global_strides[1] = {1024u};
    const cuuint32_t box_dim[2] = {64u, 64u};
    const cuuint32_t elem_strides[2] = {1u, 1u};
    const CUresult res = cuTensorMapEncodeTiled(
        &out_map,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        2,
        const_cast<std::uint8_t*>(shadow.kv),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS;
}

template <class Kernel>
cudaError_t configure_and_launch_decode_shadow(
    const DecodeShadowArguments& args,
    std::uint32_t cap,
    dim3 grid,
    cudaStream_t stream,
    bool pdl) {
    static std::mutex attr_mu;
    static std::uint32_t configured_mask = 0u;
    int dev = 0;
    const cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess) return dev_err;
    if (dev >= 0 && dev < 32 && ((configured_mask & (1u << dev)) == 0u)) {
        const std::lock_guard<std::mutex> lock(attr_mu);
        if ((configured_mask & (1u << dev)) == 0u) {
            cudaError_t err = cudaFuncSetAttribute(
                decode_shadow_mla_kernel<Kernel>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                Kernel::kSharedBytes);
            if (err != cudaSuccess) return err;
            err = cudaFuncSetAttribute(
                decode_shadow_mla_kernel<Kernel>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
            if (err != cudaSuccess) return err;
            if constexpr (Kernel::kClusterSize > 1) {
                err = cudaFuncSetAttribute(
                    decode_shadow_mla_kernel<Kernel>,
                    cudaFuncAttributeNonPortableClusterSizeAllowed,
                    1);
                if (err != cudaSuccess) return err;
            }
            configured_mask |= (1u << dev);
        }
    }

    cudaLaunchAttribute attrs[2]{};
    int num_attrs = 0;
    if constexpr (Kernel::kClusterSize > 1) {
        attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[num_attrs].val.clusterDim = {1u, static_cast<unsigned>(Kernel::kClusterSize), 1u};
        ++num_attrs;
    }
    if (pdl) {
        attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(Kernel::kThreads);
    cfg.dynamicSmemBytes = Kernel::kSharedBytes;
    cfg.stream = stream;
    if (num_attrs > 0) {
        cfg.attrs = attrs;
        cfg.numAttrs = num_attrs;
    }
    return cudaLaunchKernelEx(&cfg, decode_shadow_mla_kernel<Kernel>, args, cap);
}

inline cudaError_t launch_reduce_decode_shadow_split_kv(
    const DecodeShadowArguments& args,
    std::uint32_t cap,
    cudaStream_t stream,
    bool pdl) {
    cudaLaunchAttribute attr{};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(cap, 16u, 1u);
    cfg.blockDim = dim3(64u);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream = stream;
    if (pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, reduce_decode_shadow_split_kv_kernel, args, cap);
}

inline std::size_t align_up_256(std::size_t x) {
    return (x + 255u) & ~static_cast<std::size_t>(255u);
}

}  // namespace

cudaError_t launch_gather_topk_union_nvfp4_to_fp16(
    const GatherDecodeShadowParams& params, cudaStream_t stream) {
    if (!valid_sparse_mla_page_params(params.tokens_per_page, params.compress_ratio)) {
        return cudaErrorInvalidValue;
    }
    if (params.num_requests == 0u) return cudaSuccess;
    if (params.latent_base == nullptr || params.page_table == nullptr ||
        params.query_spans == nullptr || params.topk_positions == nullptr ||
        params.topk_counts == nullptr || params.shadow_kv == nullptr ||
        params.union_counts == nullptr || params.union_masks == nullptr ||
        params.max_u == 0u || (params.max_u % 64u) != 0u) {
        return cudaErrorInvalidValue;
    }
    std::uint32_t gather_splits = 1u;
    if (params.num_requests <= 16u) {
        gather_splits = std::min<std::uint32_t>(16u, std::max<std::uint32_t>(1u, 132u / params.num_requests));
    } else if (params.num_requests <= 44u) {
        gather_splits = 4u;
    } else if (params.num_requests <= 132u) {
        gather_splits = 2u;
    }
    const std::size_t total_union_elems =
        static_cast<std::size_t>(params.num_requests) * static_cast<std::size_t>(params.max_u);
    const int wb_env = parse_env_int("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_STORE_WB", 0);
    const bool use_wb = (wb_env != 0);
    const bool dedup_union =
        (gather_splits > 1u) && (total_union_elems <= kStaticUnionMaxElems) &&
        (parse_env_int("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_DEDUP_UNION", 0) != 0);

    if (dedup_union) {
        std::uint32_t* union_ptr = acquire_decode_shadow_union_buf(stream);
        if (union_ptr != nullptr) {
            build_decode_shadow_union_kernel<<<dim3(params.num_requests, 1u, 1u), 256, 0, stream>>>(
                params, union_ptr);
            const cudaError_t b_err = cudaGetLastError();
            if (b_err != cudaSuccess) return b_err;
            const dim3 grid(params.num_requests, gather_splits, 1u);
            if (use_wb) {
                gather_decode_shadow_from_union_kernel<true><<<grid, 256, 0, stream>>>(params, union_ptr);
            } else {
                gather_decode_shadow_from_union_kernel<false><<<grid, 256, 0, stream>>>(params, union_ptr);
            }
            return cudaGetLastError();
        }
    }

    const dim3 grid(params.num_requests, gather_splits, 1u);
    if (use_wb) {
        gather_topk_union_nvfp4_to_fp16_kernel<true><<<grid, 256, 0, stream>>>(params);
    } else {
        gather_topk_union_nvfp4_to_fp16_kernel<false><<<grid, 256, 0, stream>>>(params);
    }
    return cudaGetLastError();
}

std::size_t decode_mla_shadow_split_workspace_bytes(
    int tp, std::uint32_t max_rows, std::int32_t splits) {
    if (tp != 4) return 0u;
    constexpr std::size_t kUnionBytes =
        static_cast<std::size_t>(256u) * 6u * kSparseMlaTopK * sizeof(std::uint32_t);
    if (splits <= 1 || max_rows == 0u) {
        return align_up_256(kUnionBytes);
    }
    const std::size_t rh = static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(splits) * 16u;
    const std::size_t o_bytes = align_up_256(rh * 512u * sizeof(float));
    const std::size_t ml_bytes = align_up_256(rh * sizeof(float));
    return o_bytes + 2u * ml_bytes + align_up_256(kUnionBytes);
}

cudaError_t launch_sparse_mla_decode_shadow(
    int tp,
    std::uint32_t cap,
    const SparseMlaInputs& inputs,
    const SparseMlaOutputs& outputs,
    const DecodeShadowKvInputs& shadow,
    void* union_workspace,
    std::size_t union_workspace_bytes,
    cudaStream_t stream,
    bool pdl) {
    if (tp != 4 || inputs.mode == SparseMlaMode::prefill ||
        inputs.long_kv == SparseMlaLongKv::none || !outputs.bf16_raw) {
        return cudaErrorNotSupported;
    }
    {
        const std::uint32_t cr = (inputs.long_kv == SparseMlaLongKv::c2) ? 2u : 1u;
        if (!valid_sparse_mla_page_params(inputs.pages.tokens_per_page, cr)) {
            return cudaErrorInvalidValue;
        }
    }
    if (inputs.request_count == 0u || cap == 0u) return cudaSuccess;
    if (shadow.kv == nullptr || shadow.union_counts == nullptr || shadow.union_masks == nullptr ||
        shadow.max_u == 0u || (shadow.max_u % 64u) != 0u ||
        shadow.total_rows < inputs.request_count * shadow.max_u) {
        return cudaErrorNotSupported;
    }
    if (outputs.fp8_blk128) {
        if (outputs.ctx == nullptr || outputs.ctx_scales == nullptr) return cudaErrorInvalidValue;
    } else {
        if (outputs.ctx_bf16.data == nullptr) return cudaErrorInvalidValue;
    }

    const std::int32_t max_r =
        (shadow.max_rows_per_req > 0) ? shadow.max_rows_per_req : 6;
    if (max_r > 6) return cudaErrorNotSupported;
    const std::int32_t head_groups = (max_r == 6 || shadow.head_groups == 2) ? 2 : 1;
    const std::int32_t splits = std::max<std::int32_t>(1, std::min<std::int32_t>(shadow.splits, 16));
    constexpr std::size_t kUnionBytes =
        static_cast<std::size_t>(256u) * 6u * kSparseMlaTopK * sizeof(std::uint32_t);

    DecodeShadowArguments args{};
    args.in = inputs;
    args.out = outputs;
    args.shadow = shadow;
    args.splits = static_cast<std::uint32_t>(splits);
    args.has_tma_map = make_decode_shadow_tma_map(shadow, args.shadow_map);

    auto bind_union_ws = [&]() -> bool {
        if (shadow.split_workspace != nullptr && shadow.split_workspace_bytes >= align_up_256(kUnionBytes)) {
            args.unions = static_cast<std::uint32_t*>(shadow.split_workspace);
            return true;
        }
        if (union_workspace != nullptr && union_workspace_bytes >= kUnionBytes) {
            args.unions = static_cast<std::uint32_t*>(union_workspace);
            return true;
        }
        return false;
    };

    if (head_groups == 2) {
        if (!bind_union_ws()) return cudaErrorNotSupported;
        if (splits <= 1) {
            const dim3 grid(inputs.request_count, 1u, 2u);
            return configure_and_launch_decode_shadow<RowsS16ShadowDecodeHg2<6, 1>>(
                args, cap, grid, stream, pdl);
        }
        if (splits == 2) {
            const dim3 grid(inputs.request_count, 2u, 2u);
            return configure_and_launch_decode_shadow<RowsS16ShadowDecodeHg2<6, 2>>(
                args, cap, grid, stream, pdl);
        }
        if (splits <= 4) {
            args.splits = 4u;
            const dim3 grid(inputs.request_count, 4u, 2u);
            return configure_and_launch_decode_shadow<RowsS16ShadowDecodeHg2<6, 4>>(
                args, cap, grid, stream, pdl);
        }
        args.splits = 8u;
        const dim3 grid(inputs.request_count, 8u, 2u);
        return configure_and_launch_decode_shadow<RowsS16ShadowDecodeHg2<6, 8>>(
            args, cap, grid, stream, pdl);
    }

    if (splits == 1) {
        if (!bind_union_ws()) return cudaErrorNotSupported;
        const dim3 grid(inputs.request_count, 1u, 1u);
        if (max_r <= 4) {
            return configure_and_launch_decode_shadow<RowsS16ShadowDecode<16, 4, false>>(
                args, cap, grid, stream, pdl);
        }
        return configure_and_launch_decode_shadow<RowsS16ShadowDecode<16, 5, false>>(
            args, cap, grid, stream, pdl);
    }

    const std::size_t need_ws = decode_mla_shadow_split_workspace_bytes(tp, cap, splits);
    if (shadow.split_workspace == nullptr || shadow.split_workspace_bytes < need_ws) {
        return cudaErrorNotSupported;
    }
    auto* ws_base = static_cast<std::uint8_t*>(shadow.split_workspace);
    const std::size_t rh = static_cast<std::size_t>(cap) * static_cast<std::size_t>(splits) * 16u;
    const std::size_t o_bytes = align_up_256(rh * 512u * sizeof(float));
    const std::size_t ml_bytes = align_up_256(rh * sizeof(float));
    args.o_part = reinterpret_cast<float*>(ws_base);
    args.m_part = reinterpret_cast<float*>(ws_base + o_bytes);
    args.l_part = reinterpret_cast<float*>(ws_base + o_bytes + ml_bytes);
    args.unions = reinterpret_cast<std::uint32_t*>(ws_base + o_bytes + 2u * ml_bytes);

    const dim3 grid(inputs.request_count, static_cast<std::uint32_t>(splits), 1u);
    cudaError_t err = (max_r <= 4)
                          ? configure_and_launch_decode_shadow<RowsS16ShadowDecode<16, 4, true>>(
                                args, cap, grid, stream, pdl)
                          : configure_and_launch_decode_shadow<RowsS16ShadowDecode<16, 5, true>>(
                                args, cap, grid, stream, pdl);
    if (err != cudaSuccess) return err;

    return launch_reduce_decode_shadow_split_kv(args, cap, stream, pdl);
}

std::size_t sparse_mla_shadow_workspace_bytes(int tp, bool dense_causal) {
    if (dense_causal) return 0u;
    const int max_r = (tp == 8) ? 8 : 4;
    return static_cast<std::size_t>(256) * static_cast<std::size_t>(max_r) * kSparseMlaTopK * 4u;
}

cudaError_t launch_build_fp8_shadow_kv(const BuildShadowKvParams& params, cudaStream_t stream) {
    if (!valid_sparse_mla_page_params(params.tokens_per_page, params.compress_ratio)) {
        return cudaErrorInvalidValue;
    }
    if (params.num_requests == 0u || params.cap_rows == 0u) return cudaSuccess;
    if (params.latent_base == nullptr || params.page_table == nullptr ||
        params.shadow_kv == nullptr || (!params.is_fp16 && params.shadow_scales == nullptr) ||
        params.req_offsets == nullptr || params.req_lens == nullptr) {
        return cudaErrorInvalidValue;
    }
    compute_shadow_offsets_kernel<<<1, 1, 0, stream>>>(params);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const std::uint32_t blocks = std::min<std::uint32_t>(132u, std::max<std::uint32_t>(1u, (params.cap_rows + 7u) / 8u));
    if (params.is_fp16) {
        predecode_nvfp4_b1_to_fp16_shadow_kernel<<<blocks, 256, 0, stream>>>(params);
    } else {
        predecode_nvfp4_b1_to_fp8_shadow_kernel<<<blocks, 256, 0, stream>>>(params);
    }
    return cudaGetLastError();
}

cudaError_t launch_sparse_mla_fp8_shadow(
    int tp,
    std::uint32_t cap,
    const SparseMlaInputs& inputs,
    const SparseMlaOutputs& outputs,
    const ShadowKvInputs& shadow,
    void* workspace,
    std::size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl) {
    if (parse_env_int("KEEL_DEEPSEEK_V41_MLA_FP8_SHADOW", 1) == 0) {
        return cudaErrorNotSupported;
    }
    if ((tp != 4 && tp != 8) || inputs.mode != SparseMlaMode::prefill ||
        inputs.long_kv == SparseMlaLongKv::none || !outputs.bf16_raw) {
        return cudaErrorNotSupported;
    }
    {
        const std::uint32_t cr = (inputs.long_kv == SparseMlaLongKv::c2) ? 2u : 1u;
        if (!valid_sparse_mla_page_params(inputs.pages.tokens_per_page, cr)) {
            return cudaErrorInvalidValue;
        }
    }
    if (shadow.kv == nullptr || (!shadow.is_fp16 && shadow.scales == nullptr) ||
        shadow.req_offsets == nullptr || shadow.req_lens == nullptr || shadow.total_rows < 64u) {
        return cudaErrorNotSupported;
    }
    if (outputs.fp8_blk128) {
        if (outputs.ctx == nullptr || outputs.ctx_scales == nullptr) return cudaErrorInvalidValue;
    } else {
        if (outputs.ctx_bf16.data == nullptr) return cudaErrorInvalidValue;
    }

    ShadowArguments args{};
    args.in = inputs;
    args.out = outputs;
    args.shadow = shadow;
    args.unions = static_cast<std::uint32_t*>(workspace);
    args.has_tma_map = false;

    const int dc_mode = shadow.dense_causal ? parse_env_int("KEEL_DEEPSEEK_V41_MLA_DENSE_CAUSAL_MODE", 1) : 0;
    if (shadow.dense_causal && dc_mode > 0) {
        args.has_tma_map = make_shadow_tma_map(shadow, args.shadow_map);
    }

    if (shadow.is_fp16) {
        const bool use_dc = shadow.dense_causal && (dc_mode >= 1);
        int sel_r = 1;
        if (tp == 4) {
            sel_r = (cap >= 512u) ? 4 : ((cap >= 256u) ? 2 : 1);
        } else {
            sel_r = (cap >= 1024u) ? 8 : ((cap >= 512u) ? 4 : ((cap >= 256u) ? 2 : 1));
        }
        const std::size_t need_ws = use_dc
            ? 0u
            : (static_cast<std::size_t>(256) * static_cast<std::size_t>(sel_r) * kSparseMlaTopK * 4u);
        if (!use_dc && (workspace == nullptr || workspace_bytes < need_ws)) {
            return cudaErrorNotSupported;
        }
        if (tp == 4) {
            if (sel_r == 4) {
                return use_dc ? launch_rows_s16_shadow_inst<16, 4, true>(args, cap, stream, pdl)
                              : launch_rows_s16_shadow_inst<16, 4, false>(args, cap, stream, pdl);
            }
            if (sel_r == 2) {
                return use_dc ? launch_rows_s16_shadow_inst<16, 2, true>(args, cap, stream, pdl)
                              : launch_rows_s16_shadow_inst<16, 2, false>(args, cap, stream, pdl);
            }
            return use_dc ? launch_rows_s16_shadow_inst<16, 1, true>(args, cap, stream, pdl)
                          : launch_rows_s16_shadow_inst<16, 1, false>(args, cap, stream, pdl);
        }
        if (sel_r == 8) {
            return use_dc ? launch_rows_s16_shadow_inst<8, 8, true>(args, cap, stream, pdl)
                          : launch_rows_s16_shadow_inst<8, 8, false>(args, cap, stream, pdl);
        }
        if (sel_r == 4) {
            return use_dc ? launch_rows_s16_shadow_inst<8, 4, true>(args, cap, stream, pdl)
                          : launch_rows_s16_shadow_inst<8, 4, false>(args, cap, stream, pdl);
        }
        if (sel_r == 2) {
            return use_dc ? launch_rows_s16_shadow_inst<8, 2, true>(args, cap, stream, pdl)
                          : launch_rows_s16_shadow_inst<8, 2, false>(args, cap, stream, pdl);
        }
        return use_dc ? launch_rows_s16_shadow_inst<8, 1, true>(args, cap, stream, pdl)
                      : launch_rows_s16_shadow_inst<8, 1, false>(args, cap, stream, pdl);
    }

    if (shadow.dense_causal && dc_mode == 2) {
        if (tp == 4) return launch_dense_bm64_inst<16>(args, cap, stream, pdl);
        return launch_dense_bm64_inst<8>(args, cap, stream, pdl);
    }

    const bool use_dc = shadow.dense_causal && (dc_mode == 1);
    int sel_r = 1;
    if (tp == 4) {
        sel_r = (cap >= 512u) ? 4 : ((cap >= 256u) ? 2 : 1);
    } else {
        sel_r = (cap >= 1024u) ? 8 : ((cap >= 512u) ? 4 : ((cap >= 256u) ? 2 : 1));
    }
    const std::size_t need_ws = use_dc
        ? 0u
        : (static_cast<std::size_t>(256) * static_cast<std::size_t>(sel_r) * kSparseMlaTopK * 4u);
    if (!use_dc && (workspace == nullptr || workspace_bytes < need_ws)) {
        return cudaErrorNotSupported;
    }

    if (tp == 4) {
        if (sel_r == 4) {
            return use_dc ? launch_rows_fp8_shadow_inst<16, 4, true>(args, cap, stream, pdl)
                          : launch_rows_fp8_shadow_inst<16, 4, false>(args, cap, stream, pdl);
        }
        if (sel_r == 2) {
            return use_dc ? launch_rows_fp8_shadow_inst<16, 2, true>(args, cap, stream, pdl)
                          : launch_rows_fp8_shadow_inst<16, 2, false>(args, cap, stream, pdl);
        }
        return use_dc ? launch_rows_fp8_shadow_inst<16, 1, true>(args, cap, stream, pdl)
                      : launch_rows_fp8_shadow_inst<16, 1, false>(args, cap, stream, pdl);
    }

    if (sel_r == 8) {
        return use_dc ? launch_rows_fp8_shadow_inst<8, 8, true>(args, cap, stream, pdl)
                      : launch_rows_fp8_shadow_inst<8, 8, false>(args, cap, stream, pdl);
    }
    if (sel_r == 4) {
        return use_dc ? launch_rows_fp8_shadow_inst<8, 4, true>(args, cap, stream, pdl)
                      : launch_rows_fp8_shadow_inst<8, 4, false>(args, cap, stream, pdl);
    }
    if (sel_r == 2) {
        return use_dc ? launch_rows_fp8_shadow_inst<8, 2, true>(args, cap, stream, pdl)
                      : launch_rows_fp8_shadow_inst<8, 2, false>(args, cap, stream, pdl);
    }
    return use_dc ? launch_rows_fp8_shadow_inst<8, 1, true>(args, cap, stream, pdl)
                  : launch_rows_fp8_shadow_inst<8, 1, false>(args, cap, stream, pdl);
}

}  // namespace deepseek_v41::kernels::sm90a
