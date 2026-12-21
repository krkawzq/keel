#include "mla_views.h"

#include <cstdint>

namespace keel_deepseek_v41 {
namespace {

constexpr int kPackMaxTopK = 512;
constexpr int kPackThreads = 256;
constexpr std::uint32_t kInvalidKey = 0xffffffffu;

// 1 CTA per row: loads up to 512 int32 indices, maps negative padding to
// kInvalidKey, sorts ascending via bitonic network in shared memory so valid
// positions pack tightly in [0..count), and writes the valid count.
__global__ void pack_indexer_topk_kernel(
    const std::int32_t* __restrict__ topk_indices, std::size_t in_row_stride,
    std::int32_t* __restrict__ topk_positions_out, std::size_t out_row_stride,
    std::int32_t* __restrict__ topk_counts_out,
    std::uint32_t in_cols, std::uint32_t out_cols) {
    __shared__ std::uint32_t s_keys[kPackMaxTopK];
    __shared__ std::uint32_t s_warp_counts[kPackThreads / 32];

    const std::uint32_t row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const std::int32_t* row_in = topk_indices + static_cast<std::size_t>(row) * in_row_stride;

    std::uint32_t valid_count = 0;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const std::uint32_t idx = tid + static_cast<std::uint32_t>(p * kPackThreads);
        std::uint32_t key = kInvalidKey;
        if (idx < in_cols) {
            const std::int32_t v = row_in[idx];
            if (v >= 0) {
                key = static_cast<std::uint32_t>(v);
                ++valid_count;
            }
        }
        s_keys[idx] = key;
    }

    // Reduce valid count across the CTA.
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        valid_count += __shfl_down_sync(0xffffffffu, valid_count, offset);
    }
    if ((tid & 31u) == 0u) {
        s_warp_counts[tid >> 5] = valid_count;
    }

    // In-place bitonic sort over 512 uint32 keys (ascending).
    for (unsigned k = 2u; k <= kPackMaxTopK; k <<= 1u) {
        for (unsigned j = k >> 1u; j >= 1u; j >>= 1u) {
            __syncthreads();
            const unsigned mask = j - 1u;
            const unsigned lo = ((tid & ~mask) << 1u) | (tid & mask);
            const unsigned hi = lo | j;
            const std::uint32_t a = s_keys[lo];
            const std::uint32_t b = s_keys[hi];
            const bool ascending = (lo & k) == 0u;
            if (ascending ? (a > b) : (a < b)) {
                s_keys[lo] = b;
                s_keys[hi] = a;
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        std::uint32_t total = 0;
        #pragma unroll
        for (int w = 0; w < kPackThreads / 32; ++w) {
            total += s_warp_counts[w];
        }
        topk_counts_out[row] = static_cast<std::int32_t>(total);
    }

    std::int32_t* row_out = topk_positions_out + static_cast<std::size_t>(row) * out_row_stride;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const std::uint32_t idx = tid + static_cast<std::uint32_t>(p * kPackThreads);
        if (idx < out_cols) {
            const std::uint32_t key = s_keys[idx];
            row_out[idx] = (key == kInvalidKey) ? 0 : static_cast<std::int32_t>(key);
        }
    }
}

}  // namespace

cudaError_t launch_pack_indexer_topk(
    const std::int32_t* topk_indices, std::size_t in_row_stride,
    std::int32_t* topk_positions_out, std::size_t out_row_stride,
    std::int32_t* topk_counts_out,
    std::uint32_t num_rows, std::uint32_t in_cols, std::uint32_t out_cols,
    cudaStream_t stream) {
    if (num_rows == 0) return cudaSuccess;
    if (in_cols > kPackMaxTopK) return cudaErrorInvalidValue;
    pack_indexer_topk_kernel<<<dim3(num_rows), dim3(kPackThreads), 0, stream>>>(
        topk_indices, in_row_stride, topk_positions_out, out_row_stride, topk_counts_out,
        in_cols, out_cols);
    return cudaGetLastError();
}

}  // namespace keel_deepseek_v41
