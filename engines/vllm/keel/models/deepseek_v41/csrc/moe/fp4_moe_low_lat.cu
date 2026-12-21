// SM90a fp4_low_lat (T <= 8, KB=4) launcher & preparation for Keel DeepSeek V4.1.

#include "moe/fp4_experts/experts_low_lat.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace keel_deepseek_v41 {

namespace d3 = deepseek_v41::kernels::sm90a::moe::fp4;
namespace d3lat = deepseek_v41::kernels::sm90a::moe::fp4_low_lat;
namespace moe_c = deepseek_v41::kernels::sm90a::moe;

cudaError_t prepare_fp4_low_lat_kernels(int tp_size) {
    int sms = 0;
    if (tp_size == 4) {
        {
            using C = d3::Tp4Res8;
            constexpr int smem = static_cast<int>(d3lat::smem_bytes<C>());
            cudaError_t e = d3::launch_sms<&d3lat::experts_fp4_low_lat_kernel<C, 0, d3lat::kDefaultKB<C>, false>, smem>(true, sms);
            if (e != cudaSuccess) return e;
            e = d3::launch_sms<&d3lat::experts_fp4_low_lat_kernel<C, 0, d3lat::kDefaultKB<C>, true>, smem>(true, sms);
            if (e != cudaSuccess) return e;
        }
        {
            using C = d3::Tp4G8;
            constexpr int smem = static_cast<int>(d3lat::smem_bytes<C>());
            cudaError_t e = d3::launch_sms<&d3lat::experts_fp4_low_lat_kernel<C, 0, d3lat::kDefaultKB<C>, false>, smem>(true, sms);
            if (e != cudaSuccess) return e;
            return d3::launch_sms<&d3lat::experts_fp4_low_lat_kernel<C, 0, d3lat::kDefaultKB<C>, true>, smem>(true, sms);
        }
    }
    if (tp_size == 8) {
        {
            using C = d3::Tp8Res8;
            constexpr int smem = static_cast<int>(d3lat::smem_bytes<C>());
            cudaError_t e = d3::launch_sms<&d3lat::experts_fp4_low_lat_kernel<C, 0, d3lat::kDefaultKB<C>, false>, smem>(true, sms);
            if (e != cudaSuccess) return e;
            e = d3::launch_sms<&d3lat::experts_fp4_low_lat_kernel<C, 0, d3lat::kDefaultKB<C>, true>, smem>(true, sms);
            if (e != cudaSuccess) return e;
        }
        {
            using C = d3::Tp8G8;
            constexpr int smem = static_cast<int>(d3lat::smem_bytes<C>());
            cudaError_t e = d3::launch_sms<&d3lat::experts_fp4_low_lat_kernel<C, 0, d3lat::kDefaultKB<C>, false>, smem>(true, sms);
            if (e != cudaSuccess) return e;
            return d3::launch_sms<&d3lat::experts_fp4_low_lat_kernel<C, 0, d3lat::kDefaultKB<C>, true>, smem>(true, sms);
        }
    }
    return cudaErrorInvalidValue;
}

std::size_t fp4_low_lat_workspace_bytes(int tp_size, int top_k) {
    const int sms = d3::device_sms();
    if (sms <= 0) return 0;
    if (tp_size == 4) {
        return d3::workspace_layout<d3::Tp4Res8>(d3lat::kMaxRows, top_k, sms).total;
    }
    if (tp_size == 8) {
        return d3::workspace_layout<d3::Tp8Res8>(d3lat::kMaxRows, top_k, sms).total;
    }
    return 0;
}

int launch_fp4_low_lat_res8(const moe_c::MoeLaunch& launch, int tp_size, cudaStream_t stream) {
    d3lat::Params tune{};
    tune.x_before_wait = false;
    if (tp_size == 4) {
        return d3lat::launch<d3::Tp4Res8>(launch, stream, &tune);
    }
    if (tp_size == 8) {
        return d3lat::launch<d3::Tp8Res8>(launch, stream, &tune);
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

int launch_fp4_low_lat_g8(const moe_c::MoeLaunch& launch, int tp_size, cudaStream_t stream) {
    d3lat::Params tune{};
    tune.x_before_wait = false;
    tune.opt = d3lat::kOptXsAsync;
    if (tp_size == 4) {
        return d3lat::launch<d3::Tp4G8>(launch, stream, &tune);
    }
    if (tp_size == 8) {
        return d3lat::launch<d3::Tp8G8>(launch, stream, &tune);
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

}  // namespace keel_deepseek_v41
