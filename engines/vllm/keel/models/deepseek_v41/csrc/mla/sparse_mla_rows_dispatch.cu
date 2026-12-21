#include "sparse_mla_instances.h"
#include "sparse_mla_rows_launch.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

// Extern declarations for instances compiled in sparse_mla_rows_h16_b1.cu and sparse_mla_rows_h8_b1_*.cu.
#define DEEPSEEK_V41_ROWS_R_EXTERN(H, R, C)                                                    \
    extern template cudaError_t prepare_rows<H, R, C, 0, false>(const LaunchSpec&);     \
    extern template cudaError_t prepare_rows<H, R, C, 1, false>(const LaunchSpec&);     \
    extern template cudaError_t prepare_rows<H, R, C, 2, false>(const LaunchSpec&);     \
    extern template cudaError_t prepare_rows<H, R, C, 3, false>(const LaunchSpec&);

DEEPSEEK_V41_ROWS_R_EXTERN(16, 1, 0)
DEEPSEEK_V41_ROWS_R_EXTERN(16, 2, 0)
DEEPSEEK_V41_ROWS_R_EXTERN(16, 4, 0)
DEEPSEEK_V41_ROWS_R_EXTERN(8, 1, 0)
DEEPSEEK_V41_ROWS_R_EXTERN(8, 2, 0)
DEEPSEEK_V41_ROWS_R_EXTERN(8, 4, 0)
DEEPSEEK_V41_ROWS_R_EXTERN(8, 8, 0)

// Explicit instantiation of TP4 R=5 1-CTA/request 1-wave RowsS16 kernel.
DEEPSEEK_V41_ROWS_R(16, 5, 0)

namespace {

template <int Heads, int R>
cudaError_t pick_ctx(int ctx, const LaunchSpec& spec) {
    switch (ctx) {
        case 0: return prepare_rows<Heads, R, 0, 0, false>(spec);
        case 1: return prepare_rows<Heads, R, 0, 1, false>(spec);
        case 2: return prepare_rows<Heads, R, 0, 2, false>(spec);
        case 3: return prepare_rows<Heads, R, 0, 3, false>(spec);
        default: return cudaErrorNotSupported;
    }
}

}  // namespace

bool rows_supported(int heads, int rows_per_cta) {
    if (heads == 16) return rows_per_cta == 1 || rows_per_cta == 2 || rows_per_cta == 4 || rows_per_cta == 5;
    if (heads == 8) return rows_per_cta == 1 || rows_per_cta == 2 || rows_per_cta == 4 || rows_per_cta == 8;
    return false;
}

// One top-k union slot (R x 512 entries) per SM ID; one CTA per SM.
std::size_t rows_workspace_bytes(int, int rows_per_cta) {
    return static_cast<std::size_t>(256) * rows_per_cta * kSparseMlaTopK * 4;
}

cudaError_t prepare_rows_plan(int heads, int rows_per_cta, int codec, const LaunchSpec& spec, bool debug) {
    if (codec != 0 || debug) return cudaErrorNotSupported;
    const auto& out = *spec.out;
    int ctx = 0;
    if (out.bf16_raw) {
        if (out.fp8_blk128) {
            if (out.ctx == nullptr || out.ctx_scales == nullptr) return cudaErrorInvalidValue;
        } else {
            if (out.ctx_bf16.data == nullptr) return cudaErrorInvalidValue;
        }
        ctx = 3;
    } else {
        if (out.ctx == nullptr && out.ctx_bf16.data == nullptr) return cudaErrorInvalidValue;
        ctx = out.ctx_bf16.data == nullptr ? 0 : (out.ctx == nullptr ? 1 : 2);
    }
    if (heads == 16) {
        switch (rows_per_cta) {
            case 1: return pick_ctx<16, 1>(ctx, spec);
            case 2: return pick_ctx<16, 2>(ctx, spec);
            case 4: return pick_ctx<16, 4>(ctx, spec);
            case 5: return pick_ctx<16, 5>(ctx, spec);
            default: return cudaErrorNotSupported;
        }
    }
    switch (rows_per_cta) {
        case 1: return pick_ctx<8, 1>(ctx, spec);
        case 2: return pick_ctx<8, 2>(ctx, spec);
        case 4: return pick_ctx<8, 4>(ctx, spec);
        case 8: return pick_ctx<8, 8>(ctx, spec);
        default: return cudaErrorNotSupported;
    }
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
