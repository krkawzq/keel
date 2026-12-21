#pragma once

// Host launch entrypoints for local and TP4/TP8 SM90a mHC junction kernels.

#include "mhc_types.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace keel_deepseek_v41::mhc {

// Pre-configures CUDA kernel attributes (dynamic shared memory, non-portable
// cluster sizes, carveout) on the current device before CUDA Graph capture.
cudaError_t prepare_mhc_kernels();

cudaError_t launch_mhc_expand_pre(const MhcExpandParams& params, bool weight_is_f32, cudaStream_t stream);

cudaError_t launch_mhc_mixes(const MhcMixesParams& params, cudaStream_t stream);

cudaError_t launch_mhc_fused_post_pre(const MhcPostPreParams& params, bool x_is_f32, bool weight_is_f32,
                                      cudaStream_t stream);

cudaError_t launch_mhc_final_collapse(const MhcFinalCollapseParams& params, bool x_is_f32, cudaStream_t stream);

cudaError_t launch_mhc_oneshot_final_collapse_tp_step(const MhcFinalCollapseParams& params, int tp, bool x_is_f32,
                                                      cudaStream_t stream);

cudaError_t launch_mhc_oneshot_final_collapse_tp_step_combine(const MhcFinalCollapseParams& params, int tp,
                                                              cudaStream_t stream);

cudaError_t launch_mhc_oneshot_expand_pre_tp_step(const MhcExpandParams& params, int tp, bool weight_is_f32,
                                                  cudaStream_t stream);

cudaError_t launch_mhc_oneshot_tp_step(const MhcPostPreParams& params, int tp, bool x_is_f32, bool weight_is_f32,
                                       cudaStream_t stream);

cudaError_t launch_mhc_oneshot_tp_step_combine(const MhcPostPreParams& params, int tp, bool weight_is_f32,
                                               cudaStream_t stream);

cudaError_t launch_mhc_exchange_ar(const PartialSource& source, const void* x_partial, std::uint32_t rows, int tp,
                                   bool x_is_f32, CommMode mode, cudaStream_t stream);

cudaError_t launch_mhc_exchange_ar_combine(const PartialSource& source, const MhcCombineParams& combine,
                                           std::uint32_t rows, int tp, CommMode mode, cudaStream_t stream);

cudaError_t launch_mhc_exchange_p2p_post_pre(const PartialSource& source, const MhcPostPreParams& params, int tp,
                                             bool x_is_f32, bool weight_is_f32, cudaStream_t stream);

cudaError_t launch_mhc_exchange_p2p_combine_post_pre(const PartialSource& source, const MhcPostPreParams& params,
                                                     int tp, bool weight_is_f32, cudaStream_t stream);

cudaError_t launch_mhc_exchange_p2p_final_collapse(const PartialSource& source, const MhcFinalCollapseParams& params,
                                                   int tp, bool x_is_f32, cudaStream_t stream);

cudaError_t launch_mhc_exchange_p2p_combine_final_collapse(const PartialSource& source,
                                                           const MhcFinalCollapseParams& params, int tp,
                                                           cudaStream_t stream);

cudaError_t launch_mhc_trim_block_rows_quad(const Bf16Bits* res_in, Bf16Bits* res_out, const float* pre_in,
                                            float* pre_out, const float* post_in, float* post_out,
                                            const float* rmix_in, float* rmix_out, std::uint32_t num_blocks,
                                            std::uint32_t block_size, std::uint32_t active_steps,
                                            cudaStream_t stream);

}  // namespace keel_deepseek_v41::mhc
