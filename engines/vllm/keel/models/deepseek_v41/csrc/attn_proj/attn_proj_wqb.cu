#include "attn_proj_common.cuh"
#include "attn_proj_gemv.cuh"
#include "attn_proj_mma.cuh"
#include "attn_proj_ops.h"
#include "attn_proj_qgmma_skinny.cuh"
#include "attn_proj_qgmma_ws.cuh"
#include "attn_proj_wgmma.cuh"

#include <array>
#include <cstdint>
#include <mutex>
#include <optional>

namespace keel_deepseek_v41::attn_proj {

namespace {

inline int align_up_int(int v, int a) {
    return ((v + a - 1) / a) * a;
}

inline constexpr int kStaticQrMaxT = 512;
__device__ alignas(128) std::uint8_t g_wqb_qr_fp8[kStaticQrMaxT * 1280];
__device__ alignas(128) std::uint32_t g_wqb_qr_scales[10 * kStaticQrMaxT];

std::array<AttnProjScratchSlot, kMaxScratchDevices>& wqb_qr_pool() {
    static auto* pool = new std::array<AttnProjScratchSlot, kMaxScratchDevices>();
    return *pool;
}

std::array<CaptureFp8PoolState, kMaxScratchDevices>& wqb_qr_capture_pool() {
    static auto* pool = new std::array<CaptureFp8PoolState, kMaxScratchDevices>();
    return *pool;
}

inline constexpr int kMaxHandoffDevices = 16;

struct QrFp8HandoffSlot {
    std::optional<c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> impl;
    const void* bf16_ptr = nullptr;
    bool has_version = false;
    std::uint32_t version = 0;
    int T = 0;
    int K = 0;
    int T_aligned = 0;
    cudaStream_t stream = nullptr;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    std::uint8_t* fp8_ptr = nullptr;
    std::uint32_t* scales_ptr = nullptr;
    at::Tensor fp8_owner;
    at::Tensor scales_owner;

    void clear() {
        impl.reset();
        bf16_ptr = nullptr;
        has_version = false;
        version = 0;
        T = 0;
        K = 0;
        T_aligned = 0;
        stream = nullptr;
        cap_status = cudaStreamCaptureStatusNone;
        cap_id = 0;
        fp8_ptr = nullptr;
        scales_ptr = nullptr;
        fp8_owner = at::Tensor();
        scales_owner = at::Tensor();
    }
};

std::mutex& qr_handoff_mutex() {
    static std::mutex m;
    return m;
}

std::array<QrFp8HandoffSlot, kMaxHandoffDevices>& qr_handoff_slots() {
    static std::array<QrFp8HandoffSlot, kMaxHandoffDevices> slots;
    return slots;
}

std::array<StaticScratchOwner, kMaxHandoffDevices>& qr_static_owners() {
    static std::array<StaticScratchOwner, kMaxHandoffDevices> owners;
    return owners;
}

inline void query_stream_capture(
    cudaStream_t stream,
    cudaStreamCaptureStatus& status_out,
    unsigned long long& id_out) {
    status_out = cudaStreamCaptureStatusNone;
    id_out = 0;
    if (cudaStreamGetCaptureInfo(stream, &status_out, &id_out) != cudaSuccess) {
        status_out = cudaStreamCaptureStatusNone;
        id_out = 0;
    }
}

template <int T_PAD, int CHUNKS, int STAGES, int CLUSTER_K, bool IS_E8M0, bool BLOCK_N_GE_32, int EPI_MODE>
void launch_wqb_skinny_inst(
    const CUtensorMap& wmap,
    const CUtensorMap& amap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint16_t* q_out,
    const void* pos_ptr,
    bool pos_is_i64,
    RopeCacheArg cos_sin,
    int T,
    int T_aligned,
    int N,
    int K,
    int head_dim,
    int nope_dim,
    bool act_blk128,
    cudaStream_t stream) {
    constexpr std::size_t kWScalesBytes = static_cast<std::size_t>(BLOCK_N_GE_32 ? 2 : 64) * CHUNKS * 16u;
    constexpr std::size_t kSmemBytes =
        static_cast<std::size_t>(STAGES) * (64u * 128u + T_PAD * 128u) +
        static_cast<std::size_t>(CHUNKS) * T_PAD * 4u +
        kWScalesBytes +
        static_cast<std::size_t>(T_PAD) * 64u * 4u + 2048u;
    const int n_tiles = N / 64;
    const int m_tiles = (T + T_PAD - 1) / T_PAD;
    const dim3 grid(n_tiles * CLUSTER_K, m_tiles, 1);
    const dim3 block(128, 1, 1);
    auto* fn = attn_proj_qgmma_skinny_kernel<
        T_PAD, CHUNKS, STAGES, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32, false, EPI_MODE, true, false>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, CLUSTER_K, true,
        wmap, amap, a_scales, sd, q_out, nullptr, pos_ptr, pos_is_i64, cos_sin,
        T, T_aligned, N, K, N, 0, head_dim, nope_dim);
}

template <int T_PAD, int CHUNKS, bool IS_E8M0, int SPLIT_K, bool FUSE_Q_ROPE, bool USE_CLUSTER = false>
void launch_wqb_wgmma_inst(
    const CUtensorMap& wmap,
    const std::uint16_t* qr_ptr,
    const ScaleDesc& sd,
    const ScratchPtrs& scratch,
    std::uint16_t* q_out,
    const void* pos_ptr,
    bool pos_is_i64,
    RopeCacheArg cos_sin,
    int T,
    int N,
    int K,
    int head_dim,
    int nope_dim,
    cudaStream_t stream) {
    constexpr std::size_t kWorkBytes =
        static_cast<std::size_t>(CHUNKS) * 64u * 128u +
        static_cast<std::size_t>(CHUNKS) * 2u * T_PAD * 128u;
    constexpr std::size_t kOutBytes = 4u * static_cast<std::size_t>(T_PAD) * 64u * sizeof(float);
    constexpr std::size_t kDsmBytes = static_cast<std::size_t>(USE_CLUSTER ? SPLIT_K : 1) * static_cast<std::size_t>(T_PAD) * 64u * sizeof(float);
    constexpr std::size_t kMaxEpi = (kOutBytes > kDsmBytes) ? kOutBytes : kDsmBytes;
    constexpr std::size_t kSmemBytes = (kWorkBytes > kMaxEpi) ? kWorkBytes : kMaxEpi;
    constexpr int kClusterX = USE_CLUSTER ? SPLIT_K : 1;
    const dim3 grid(USE_CLUSTER ? ((N / 64) * SPLIT_K) : (N / 64), USE_CLUSTER ? 1 : SPLIT_K, 1);
    const dim3 block(512, 1, 1);
    auto* fn = attn_proj_wgmma_4wg_kernel<
        T_PAD, CHUNKS, IS_E8M0, SPLIT_K, false, 0, false, true, false, FUSE_Q_ROPE, USE_CLUSTER>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, kClusterX, true,
        wmap, qr_ptr, sd, scratch, q_out, nullptr, nullptr, nullptr,
        T, N, K, K, N, 0, 0.0f, pos_ptr, pos_is_i64, cos_sin, head_dim, nope_dim);
}

template <
    int BM,
    int BN,
    int STAGES,
    bool IS_E8M0,
    bool BLOCK_N_GE_32,
    int EPI_MODE,
    bool ACT_BLK128 = false,
    bool SINGLE_WG_128 = false,
    bool STREAM_K = false,
    bool CLUSTER_MCAST_A = false>
void launch_wqb_ws_inst(
    const CUtensorMap& amap,
    const CUtensorMap& bmap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint16_t* q_out,
    const void* pos_ptr,
    bool pos_is_i64,
    RopeCacheArg cos_sin,
    int T,
    int T_aligned,
    int N,
    int K,
    int head_dim,
    int nope_dim,
    cudaStream_t stream) {
    constexpr int kNumConsWgs =
        SINGLE_WG_128 ? 1 : ((BM == 128 || BN == 128 || BN == 256) ? 2 : 1);
    constexpr int kClusterX = CLUSTER_MCAST_A ? 2 : 1;
    constexpr std::size_t kSmemBytes =
        qgmma_ws_smem_bytes<BM, BN, STAGES, EPI_MODE, ACT_BLK128, SINGLE_WG_128>();
    const int m_tiles = (T + BM - 1) / BM;
    const int n_tiles = N / BN;
    const int eff_units = m_tiles * (n_tiles / kClusterX);
    const int k_chunks = K >> 7;
    const dim3 block((1 + kNumConsWgs) * 128, 1, 1);
    if constexpr (STREAM_K) {
        auto* fn = attn_proj_qgmma_ws_sk_kernel<
            BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, false, EPI_MODE, true, false, ACT_BLK128, false, SINGLE_WG_128, CLUSTER_MCAST_A>;
        static bool configured = false;
        configure_max_smem_once(fn, kSmemBytes, stream, configured);
        float* sk_partials = nullptr;
        std::uint32_t* sk_ready = nullptr;
        at::Tensor sk_partials_owner, sk_ready_owner;
        get_attn_proj_sk_scratch(stream, &sk_partials, &sk_ready, sk_partials_owner, sk_ready_owner);
        static int max_res = 0;
        const int res_clusters = cached_max_resident_clusters(fn, block.x, kSmemBytes, kClusterX, max_res);
        const int max_sk_clusters = kMaxStreamKCtas / kClusterX;
        const int eff_cap = (res_clusters < max_sk_clusters) ? res_clusters : max_sk_clusters;
        const int total_work = eff_units * k_chunks;
        const int num_ctas = ((total_work < eff_cap) ? total_work : eff_cap) * kClusterX;
        launch_sm90_kernel(
            fn, dim3(num_ctas, 1, 1), block, kSmemBytes, stream, kClusterX, true,
            amap, bmap, a_scales, sd, q_out, nullptr, pos_ptr, pos_is_i64, cos_sin,
            T, T_aligned, N, K, N, 0, head_dim, nope_dim, sk_partials, sk_ready);
    } else {
        auto* fn = attn_proj_qgmma_ws_kernel<
            BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, false, EPI_MODE, true, false, ACT_BLK128, false, SINGLE_WG_128, CLUSTER_MCAST_A>;
        static bool configured = false;
        configure_max_smem_once(fn, kSmemBytes, stream, configured);
        int eff_cap = 0;
        if constexpr (CLUSTER_MCAST_A) {
            static int max_res = 0;
            eff_cap = cached_max_resident_clusters(fn, block.x, kSmemBytes, kClusterX, max_res);
            eff_cap = apply_tbo_reserve_sms_cap(eff_cap, kClusterX, 1);
        } else {
            constexpr int kMaxCtas =
                ((BM == 64 && BN == 64) || (BM == 64 && BN == 128 && SINGLE_WG_128 && STAGES <= 4)) ? 264 : 132;
            constexpr int kCtasPerSm = (kMaxCtas > 132) ? 2 : 1;
            eff_cap = apply_tbo_reserve_sms_cap(kMaxCtas / kClusterX, kClusterX, kCtasPerSm);
        }
        const int num_ctas = ((eff_units < eff_cap) ? eff_units : eff_cap) * kClusterX;
        launch_sm90_kernel(
            fn, dim3(num_ctas, 1, 1), block, kSmemBytes, stream, kClusterX, true,
            amap, bmap, a_scales, sd, q_out, nullptr, pos_ptr, pos_is_i64, cos_sin,
            T, T_aligned, N, K, N, 0, head_dim, nope_dim);
    }
}

template <bool IS_E8M0, int EPI_MODE>
void launch_wqb(
    const at::Tensor& qr,
    const at::Tensor& weight,
    const std::uint16_t* qr_ptr,
    const ScaleDesc& sd,
    std::uint16_t* q_out,
    const void* pos_ptr,
    bool pos_is_i64,
    RopeCacheArg cos_sin,
    int T,
    int N,
    int K,
    int head_dim,
    int nope_dim,
    bool act_blk128,
    cudaStream_t stream) {
    TORCH_CHECK(K == 1280, "attn_wqb expects K=1280, got K=", K);
    constexpr bool kFuseRope = (EPI_MODE == 3);

    // T == 1 (TP4 & TP8) and T == 2 (TP4): Zero-SplitK software-pipelined W8A16 GEMV + Q-RoPE + PDL_WAIT!
    if (T == 1 || (T == 2 && N >= 8192)) {
        const auto* w_ptr = reinterpret_cast<const std::uint8_t*>(weight.data_ptr());
        const ScratchPtrs scratch{};
        const dim3 grid(N / 16, 1, 1);
        const dim3 block(256, 1, 1);
        if (T == 1) {
            launch_maybe_pdl(
                attn_proj_gemv_kernel<1, IS_E8M0, 1, false, false, false, true, false, kFuseRope>,
                grid, block, 0, stream, true,
                qr_ptr, w_ptr, sd, scratch, q_out, nullptr, nullptr, nullptr,
                T, N, K, K, N, 0, 0.0f, pos_ptr, pos_is_i64, cos_sin, head_dim, nope_dim);
        } else {
            launch_maybe_pdl(
                attn_proj_gemv_kernel<2, IS_E8M0, 1, false, false, false, true, false, kFuseRope>,
                grid, block, 0, stream, true,
                qr_ptr, w_ptr, sd, scratch, q_out, nullptr, nullptr, nullptr,
                T, N, K, K, N, 0, 0.0f, pos_ptr, pos_is_i64, cos_sin, head_dim, nope_dim);
        }
        return;
    }

    const bool prealigned = (!IS_E8M0 && sd.is_transposed_k128);

    // Small-T WQB+RoPE dispatch:
    // - TP4 prealigned (N >= 8192): BF16 MMA for T <= 8, 64x64 1WG FP8 WGMMA for T > 8 (reuses K5 QR FP8 handoff).
    // - TP4 unaligned (N >= 8192): BF16 MMA for T <= 8, 4-WG WGMMA for T = 9..16.
    // - TP8 (N < 8192): BF16/FP16 MMA across T = 2..24.
    if (T <= 8 || (!prealigned && T <= 16) || (N < 8192 && T <= 24)) {
        const auto* w_ptr = reinterpret_cast<const std::uint8_t*>(weight.data_ptr());
        const bool blk_ge_32 = (sd.bn_shift >= 5);
        auto launch_mma = [&](auto blk_tag) {
            constexpr bool BLK = decltype(blk_tag)::value;
            if (N >= 8192) {
                if (T <= 8) {
                    launch_maybe_pdl(
                        attn_proj_mma_w8a16_kernel<8, IS_E8M0, 2, 5, false, false, false, true, false, kFuseRope, BLK, false, false, false>,
                        dim3(N / 16, 1, 1), dim3(5 * 32, 1, 1), 0, stream, true,
                        qr_ptr, w_ptr, sd, q_out, nullptr, T, N, K, K, N, 0,
                        pos_ptr, pos_is_i64, cos_sin, head_dim, nope_dim);
                } else {
                    const CUtensorMap wmap = make_fp8_tma_map(weight.data_ptr(), N, K, 64, 128);
                    const ScratchPtrs scratch{};
                    launch_wqb_wgmma_inst<16, 10, IS_E8M0, 1, kFuseRope, false>(
                        wmap, qr_ptr, sd, scratch, q_out, pos_ptr, pos_is_i64, cos_sin,
                        T, N, K, head_dim, nope_dim, stream);
                }
            } else {
                if (T <= 8) {
                    launch_maybe_pdl(
                        attn_proj_mma_w8a16_kernel<8, IS_E8M0, 2, 10, false, false, false, true, false, kFuseRope, BLK, true, false, false>,
                        dim3(N / 16, 1, 1), dim3(10 * 32, 1, 1), 0, stream, true,
                        qr_ptr, w_ptr, sd, q_out, nullptr, T, N, K, K, N, 0,
                        pos_ptr, pos_is_i64, cos_sin, head_dim, nope_dim);
                } else if (T <= 16) {
                    launch_maybe_pdl(
                        attn_proj_mma_w8a16_kernel<16, IS_E8M0, 2, 10, false, false, false, true, false, kFuseRope, BLK, false, false, false>,
                        dim3(N / 16, 1, 1), dim3(10 * 32, 1, 1), 0, stream, true,
                        qr_ptr, w_ptr, sd, q_out, nullptr, T, N, K, K, N, 0,
                        pos_ptr, pos_is_i64, cos_sin, head_dim, nope_dim);
                } else {
                    launch_maybe_pdl(
                        attn_proj_mma_w8a16_kernel<32, IS_E8M0, 2, 10, false, false, false, true, false, kFuseRope, BLK, false, false, false>,
                        dim3(N / 16, 1, 1), dim3(10 * 32, 1, 1), 0, stream, true,
                        qr_ptr, w_ptr, sd, q_out, nullptr, T, N, K, K, N, 0,
                        pos_ptr, pos_is_i64, cos_sin, head_dim, nope_dim);
                }
            }
        };
        if (blk_ge_32) launch_mma(std::true_type{});
        else launch_mma(std::false_type{});
        return;
    }

    const int T_aligned = align_up_int(T, 128);
    const bool use_blk128 = prealigned
        ? true
        : (act_blk128 &&
           (IS_E8M0 ? (T > 64 && sd.bn_shift >= 5 && (sd.bk_shift == 5 || sd.bk_shift == 7))
                    : (sd.bk_shift == 7 && sd.bn_shift == 7)));

    at::Tensor w_al_dyn, sc_al_dyn;
    const void* w_tma_ptr = weight.data_ptr();
    ScaleDesc sd_eff = sd;
    if constexpr (IS_E8M0) {
        if (use_blk128) {
            auto aligned = align_e8m0_weight_k128(
                weight.data_ptr(), sd, N, K, weight.options(), w_al_dyn, sc_al_dyn, stream);
            w_tma_ptr = aligned.first;
            sd_eff = aligned.second;
        }
    }
    const CUtensorMap wmap = make_fp8_tma_map(w_tma_ptr, N, K, 64, 128);

    at::Tensor x_fp8_dyn, x_sc_dyn;
    std::uint8_t* x_fp8_ptr = nullptr;
    std::uint32_t* x_sc_ptr = nullptr;
    const int dev_idx = qr.device().index();
    bool reused_k5_fp8 = false;
    if (use_blk128) {
        reused_k5_fp8 = consume_qr_fp8_handoff(
            dev_idx, qr, T, K, T_aligned, stream, x_fp8_ptr, x_sc_ptr, x_fp8_dyn, x_sc_dyn);
    }

    if (!reused_k5_fp8) {
        invalidate_qr_fp8_handoff(dev_idx);
        prepare_qr_fp8_buffers(dev_idx, T, K, T_aligned, stream, qr.options(), x_fp8_ptr, x_sc_ptr, x_fp8_dyn, x_sc_dyn);

        if (use_blk128) {
            const int wide_ctas = (K / 256) * ((T_aligned + 15) / 16);
            if (T <= 512 && wide_ctas < 264) {
                const dim3 q_grid(K / 128, (T_aligned + 7) / 8, 1);
                launch_sm90_kernel(
                    fp8_quant_act_128_mid_t_kernel<true, false>, q_grid, dim3(128, 1, 1), 0, stream, 1, false,
                    qr_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
            } else {
                const dim3 q_grid(K / 256, (T_aligned + 15) / 16, 1);
                launch_sm90_kernel(
                    fp8_quant_act_128_kernel<true, false>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
                    qr_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
            }
        } else if (T > 64) {
            const dim3 q_grid(K / 256, (T_aligned + 15) / 16, 1);
            launch_sm90_kernel(
                mxfp8_quant_act_wide_kernel<true, false>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
                qr_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
        } else {
            const int q_grid_y = align_up_int(T, 64) / 8;
            const dim3 q_grid(K / 128, q_grid_y, 1);
            launch_sm90_kernel(
                mxfp8_quant_act_kernel<true, false>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
                qr_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
        }
    }

    const bool blk_ge_32 = (sd.bn_shift >= 5);

    auto dispatch = [&](auto blk_tag) {
        constexpr bool BLK = decltype(blk_tag)::value;
        const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 64, 128);
        auto dispatch_ws = [&](auto ws_e8_tag, auto blk128_tag) {
            constexpr bool WS_E8 = decltype(ws_e8_tag)::value;
            constexpr bool B128 = decltype(blk128_tag)::value;
            if (N >= 8192) {
                if constexpr (B128) {
                    if (T <= 64) {
                        // 64x64 1WG: 128 CTAs (1 full wave, 2 CTAs/SM) fills all SMs at T=17..64.
                        launch_wqb_ws_inst<64, 64, 5, WS_E8, BLK, EPI_MODE, true, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else if (T <= 128) {
                        launch_wqb_ws_inst<64, 128, 5, WS_E8, BLK, EPI_MODE, true, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else if (T <= 640 && (N % 256) == 0) {
                        launch_wqb_ws_inst<64, 256, 4, WS_E8, BLK, EPI_MODE, true, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else if (T >= 4096 && (N % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WQB")) {
                        launch_wqb_ws_inst<128, 128, 5, WS_E8, BLK, EPI_MODE, true, false, false, true>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else {
                        launch_wqb_ws_inst<128, 128, 5, WS_E8, BLK, EPI_MODE, true, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    }
                } else {
                    if (T <= 64) {
                        launch_wqb_ws_inst<64, 64, 5, WS_E8, BLK, EPI_MODE, false, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else if (T <= 384 && ((T % 128) != 0 || T <= 128)) {
                        launch_wqb_ws_inst<64, 128, 5, WS_E8, BLK, EPI_MODE, false, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else if (T <= 640 && (N % 256) == 0) {
                        launch_wqb_ws_inst<64, 256, 4, WS_E8, BLK, EPI_MODE, false, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else if (T >= 4096 && (N % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WQB")) {
                        launch_wqb_ws_inst<128, 128, 5, WS_E8, BLK, EPI_MODE, false, false, false, true>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else {
                        launch_wqb_ws_inst<128, 128, 5, WS_E8, BLK, EPI_MODE, false, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    }
                }
            } else {
                if constexpr (B128) {
                    if (T <= 256) {
                        // 64..256 tiles at 2 CTAs/SM (264 slots) -> 1 single wave!
                        launch_wqb_ws_inst<64, 64, 5, WS_E8, BLK, EPI_MODE, true, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else if (T <= 384) {
                        // 64x128 SINGLE_WG (zero spills!): 160..192 CTAs at 2 CTAs/SM -> 1 single wave!
                        launch_wqb_ws_inst<64, 128, 4, WS_E8, BLK, EPI_MODE, true, true, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else if (T >= 4096 && (N % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WQB")) {
                        launch_wqb_ws_inst<128, 128, 5, WS_E8, BLK, EPI_MODE, true, false, false, true>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else {
                        // 128x128: at T=512 = 128 CTAs (1 single wave, 2x less W reads than 64x128)!
                        launch_wqb_ws_inst<128, 128, 5, WS_E8, BLK, EPI_MODE, true, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    }
                } else {
                    if (T <= 128) {
                        launch_wqb_ws_inst<64, 64, 5, WS_E8, BLK, EPI_MODE, false, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else if (T <= 640 && ((T % 128) != 0 || T <= 512)) {
                        launch_wqb_ws_inst<64, 128, 5, WS_E8, BLK, EPI_MODE, false, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else if (T >= 4096 && (N % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WQB")) {
                        launch_wqb_ws_inst<128, 128, 5, WS_E8, BLK, EPI_MODE, false, false, false, true>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    } else {
                        launch_wqb_ws_inst<128, 128, 5, WS_E8, BLK, EPI_MODE, false, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, q_out, pos_ptr, pos_is_i64, cos_sin, T, T_aligned, N, K, head_dim, nope_dim, stream);
                    }
                }
            }
        };
        if constexpr (BLK) {
            if (prealigned) {
                dispatch_ws(std::true_type{}, std::true_type{});
            } else if (use_blk128) {
                dispatch_ws(std::integral_constant<bool, IS_E8M0>{}, std::true_type{});
            } else {
                dispatch_ws(std::integral_constant<bool, IS_E8M0>{}, std::false_type{});
            }
        } else {
            dispatch_ws(std::integral_constant<bool, IS_E8M0>{}, std::false_type{});
        }
    };

    if constexpr (IS_E8M0) {
        if (blk_ge_32) {
            dispatch(std::integral_constant<bool, true>{});
        } else {
            dispatch(std::integral_constant<bool, false>{});
        }
    } else {
        dispatch(std::integral_constant<bool, true>{});
    }
}

at::Tensor attn_wqb_impl(
    const at::Tensor& qr,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor* positions,
    const at::Tensor* cos_sin_cache,
    int64_t head_dim,
    int64_t nope_dim,
    bool act_blk128) {
    TORCH_CHECK(qr.is_cuda() && weight.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(qr.scalar_type() == at::kBFloat16, "qr must be BF16");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn, "weight must be float8_e4m3fn");
    TORCH_CHECK(qr.dim() == 2 && weight.dim() == 2, "qr and weight must be 2D");
    TORCH_CHECK(qr.is_contiguous() && weight.is_contiguous(), "Inputs must be contiguous");

    const int T = static_cast<int>(qr.size(0));
    const int K = static_cast<int>(qr.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int hd = static_cast<int>(head_dim);
    const int nd = static_cast<int>(nope_dim);

    TORCH_CHECK(T >= 1, "attn_wqb requires T >= 1, got ", T);
    TORCH_CHECK(weight.size(1) == K, "weight K mismatch: ", weight.size(1), " vs ", K);
    TORCH_CHECK(hd > 0 && (N % hd) == 0, "weight N (", N, ") must be divisible by head_dim (", hd, ")");
    TORCH_CHECK(K % 128 == 0 && N % 128 == 0, "K and N must be divisible by 128");

    const bool fuse_rope = (positions != nullptr && cos_sin_cache != nullptr);
    const void* pos_ptr = nullptr;
    bool pos_is_i64 = false;
    RopeCacheArg cs_arg{};
    at::Tensor cs_f32;
    if (fuse_rope) {
        TORCH_CHECK(positions->is_cuda() && cos_sin_cache->is_cuda(), "RoPE tensors must be on CUDA");
        TORCH_CHECK(positions->is_contiguous() && cos_sin_cache->is_contiguous(), "RoPE tensors must be contiguous");
        TORCH_CHECK(cos_sin_cache->dim() == 2 && cos_sin_cache->size(0) >= 1 && cos_sin_cache->size(1) == 64,
                    "cos_sin_cache must be contiguous [max_position, 64]");
        TORCH_CHECK(positions->numel() >= T, "positions length < T");
        TORCH_CHECK(hd - nd == 64 && nd % 64 == 0, "Fused Q-RoPE expects rope_dim=64 and nope_dim%64==0");
        const auto pdt = positions->scalar_type();
        TORCH_CHECK(pdt == at::kInt || pdt == at::kLong, "positions must be int32 or int64");
        pos_is_i64 = (pdt == at::kLong);
        pos_ptr = positions->data_ptr();
        if (cos_sin_cache->scalar_type() == at::kFloat) {
            cs_arg = RopeCacheArg{cos_sin_cache->data_ptr<float>(), cos_sin_cache->size(0)};
        } else {
            cs_f32 = cos_sin_cache->to(at::kFloat).contiguous();
            cs_arg = RopeCacheArg{cs_f32.data_ptr<float>(), cs_f32.size(0)};
        }
    }

    ScaleDesc sd{};
    const bool is_e8m0 = parse_scale_desc(weight_scale, N, K, sd);

    const c10::cuda::CUDAGuard guard(qr.device());
    const int n_heads = N / hd;
    at::Tensor q_out = at::empty({T, n_heads, hd}, qr.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const auto* qr_ptr = reinterpret_cast<const std::uint16_t*>(qr.data_ptr());
    auto* q_ptr = reinterpret_cast<std::uint16_t*>(q_out.data_ptr());

    if (fuse_rope) {
        if (is_e8m0) {
            launch_wqb<true, 3>(qr, weight, qr_ptr, sd, q_ptr, pos_ptr, pos_is_i64, cs_arg, T, N, K, hd, nd, act_blk128, stream);
        } else {
            launch_wqb<false, 3>(qr, weight, qr_ptr, sd, q_ptr, pos_ptr, pos_is_i64, cs_arg, T, N, K, hd, nd, act_blk128, stream);
        }
    } else {
        if (is_e8m0) {
            launch_wqb<true, 0>(qr, weight, qr_ptr, sd, q_ptr, nullptr, false, RopeCacheArg{}, T, N, K, hd, nd, act_blk128, stream);
        } else {
            launch_wqb<false, 0>(qr, weight, qr_ptr, sd, q_ptr, nullptr, false, RopeCacheArg{}, T, N, K, hd, nd, act_blk128, stream);
        }
    }

    return q_out;
}

}  // namespace

void prepare_qr_fp8_buffers(
    int device,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    const at::TensorOptions& opts,
    std::uint8_t*& fp8_out,
    std::uint32_t*& scales_out,
    at::Tensor& fp8_owner_out,
    at::Tensor& scales_owner_out) {
    if (acquire_capture_fp8_scratch(
            wqb_qr_capture_pool(), device, T, K, T_aligned, stream, fp8_out, scales_out)) {
        fp8_owner_out = at::Tensor();
        scales_owner_out = at::Tensor();
        return;
    }
    bool allow_static = (T <= kStaticQrMaxT && T_aligned <= kStaticQrMaxT && K <= 1280 &&
                         device >= 0 && device < kMaxHandoffDevices &&
                         allow_static_scratch_for_stream(qr_static_owners()[device], stream));
    if (allow_static) {
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&fp8_out), g_wqb_qr_fp8) == cudaSuccess);
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&scales_out), g_wqb_qr_scales) == cudaSuccess);
        fp8_owner_out = at::Tensor();
        scales_owner_out = at::Tensor();
    } else {
        alloc_or_reuse_fp8_scratch(
            wqb_qr_pool(), device, T, K, T_aligned, 1280,
            stream, opts, fp8_out, scales_out, fp8_owner_out, scales_owner_out);
    }
}

void publish_qr_fp8_handoff(
    int device,
    const at::Tensor& qr_bf16,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    std::uint8_t* fp8_ptr,
    std::uint32_t* scales_ptr,
    at::Tensor fp8_owner,
    at::Tensor scales_owner) {
    if (device < 0 || device >= kMaxHandoffDevices || !qr_bf16.defined()) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    query_stream_capture(stream, cap_status, cap_id);
    const auto* impl_ptr = qr_bf16.unsafeGetTensorImpl();
    const bool has_ver = impl_ptr->version_counter().enabled();
    if (!has_ver) {
        invalidate_qr_fp8_handoff(device);
        return;
    }
    const std::uint32_t ver = impl_ptr->version_counter().current_version();
    at::Tensor prev_fp8;
    at::Tensor prev_scales;
    {
        const std::lock_guard<std::mutex> lock(qr_handoff_mutex());
        auto& slot = qr_handoff_slots()[device];
        prev_fp8 = std::move(slot.fp8_owner);
        prev_scales = std::move(slot.scales_owner);
        slot.impl.emplace(qr_bf16.getIntrusivePtr());
        slot.bf16_ptr = qr_bf16.data_ptr();
        slot.has_version = has_ver;
        slot.version = ver;
        slot.T = T;
        slot.K = K;
        slot.T_aligned = T_aligned;
        slot.stream = stream;
        slot.cap_status = cap_status;
        slot.cap_id = cap_id;
        slot.fp8_ptr = fp8_ptr;
        slot.scales_ptr = scales_ptr;
        slot.fp8_owner = std::move(fp8_owner);
        slot.scales_owner = std::move(scales_owner);
    }
}

bool consume_qr_fp8_handoff(
    int device,
    const at::Tensor& qr_bf16,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    std::uint8_t*& fp8_out,
    std::uint32_t*& scales_out,
    at::Tensor& fp8_owner_out,
    at::Tensor& scales_owner_out) {
    if (device < 0 || device >= kMaxHandoffDevices || !qr_bf16.defined()) return false;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    query_stream_capture(stream, cap_status, cap_id);
    const auto* impl_ptr = qr_bf16.unsafeGetTensorImpl();
    const bool has_ver = impl_ptr->version_counter().enabled();
    if (!has_ver) return false;
    const std::uint32_t ver = impl_ptr->version_counter().current_version();
    const std::lock_guard<std::mutex> lock(qr_handoff_mutex());
    auto& slot = qr_handoff_slots()[device];
    auto locked = slot.impl.has_value() ? slot.impl->lock() : c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>();
    const bool match =
        locked &&
        locked.get() == impl_ptr &&
        slot.bf16_ptr == qr_bf16.data_ptr() &&
        slot.has_version &&
        slot.version == ver &&
        slot.T == T &&
        slot.K == K &&
        slot.T_aligned == T_aligned &&
        slot.stream == stream &&
        slot.cap_status == cap_status &&
        slot.cap_id == cap_id &&
        slot.fp8_ptr != nullptr &&
        slot.scales_ptr != nullptr;
    if (!match) {
        return false;
    }
    fp8_out = slot.fp8_ptr;
    scales_out = slot.scales_ptr;
    fp8_owner_out = std::move(slot.fp8_owner);
    scales_owner_out = std::move(slot.scales_owner);
    slot.clear();
    return true;
}

void invalidate_qr_fp8_handoff(int device) {
    if (device < 0 || device >= kMaxHandoffDevices) return;
    const std::lock_guard<std::mutex> lock(qr_handoff_mutex());
    qr_handoff_slots()[device].clear();
}

}  // namespace keel_deepseek_v41::attn_proj

namespace keel_deepseek_v41 {

at::Tensor attn_wqb_small_t_op(
    const at::Tensor& qr,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    int64_t head_dim,
    bool act_blk128) {
    return attn_proj::attn_wqb_impl(qr, weight, weight_scale, nullptr, nullptr, head_dim, head_dim - 64, act_blk128);
}

at::Tensor attn_wqb_rope_op(
    const at::Tensor& qr,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    int64_t head_dim,
    int64_t nope_dim,
    bool act_blk128) {
    return attn_proj::attn_wqb_impl(qr, weight, weight_scale, &positions, &cos_sin_cache, head_dim, nope_dim, act_blk128);
}

at::Tensor attn_wqb_rope_from_fp8_op(
    const at::Tensor& qr_fp8,
    const at::Tensor& qr_scales,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    int64_t head_dim,
    int64_t nope_dim) {
    using namespace attn_proj;
    TORCH_CHECK(qr_fp8.is_cuda() && qr_scales.is_cuda() && weight.is_cuda() && weight_scale.is_cuda(),
                "Tensors must be on CUDA");
    TORCH_CHECK(qr_fp8.device() == qr_scales.device() &&
                qr_fp8.device() == weight.device() &&
                qr_fp8.device() == weight_scale.device() &&
                qr_fp8.device() == positions.device() &&
                qr_fp8.device() == cos_sin_cache.device(),
                "All tensors in attn_wqb_rope_from_fp8 must be on the same CUDA device");
    TORCH_CHECK(qr_fp8.scalar_type() == at::kByte || qr_fp8.scalar_type() == at::kFloat8_e4m3fn,
                "qr_fp8 must be uint8 or float8_e4m3fn");
    TORCH_CHECK(qr_scales.scalar_type() == at::kInt || qr_scales.scalar_type() == at::kFloat,
                "qr_scales must be int32 or float32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn, "weight must be float8_e4m3fn");
    TORCH_CHECK(qr_fp8.dim() == 2 && qr_scales.dim() == 2 && weight.dim() == 2,
                "qr_fp8, qr_scales, weight must be 2D");
    TORCH_CHECK(qr_fp8.is_contiguous() && qr_scales.is_contiguous() && weight.is_contiguous(),
                "Inputs must be contiguous");
    TORCH_CHECK(positions.is_cuda() && cos_sin_cache.is_cuda() &&
                positions.is_contiguous() && cos_sin_cache.is_contiguous(),
                "RoPE tensors must be contiguous CUDA");
    TORCH_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.size(0) >= 1 && cos_sin_cache.size(1) == 64,
                "cos_sin_cache must be contiguous [max_position, 64]");
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(qr_fp8.data_ptr()) % 16) == 0,
                "qr_fp8 data pointer must be 16-byte aligned for TMA");
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(qr_scales.data_ptr()) % 4) == 0,
                "qr_scales data pointer must be 4-byte aligned");

    const int T = static_cast<int>(qr_fp8.size(0));
    const int K = static_cast<int>(qr_fp8.size(1));
    const int T_aligned = static_cast<int>(qr_scales.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int hd = static_cast<int>(head_dim);
    const int nd = static_cast<int>(nope_dim);

    TORCH_CHECK(T >= 1 && K == 1280 && weight.size(1) == K, "attn_wqb_rope_from_fp8 expects K=1280");
    TORCH_CHECK(qr_scales.size(0) == K / 128 && T_aligned == align_up_int(T, 128),
                "qr_scales shape mismatch: expected [", K / 128, ", ", align_up_int(T, 128), "]");
    TORCH_CHECK(hd > 0 && (N % hd) == 0 && (N % 128) == 0, "Invalid N / head_dim");
    TORCH_CHECK(positions.numel() >= T && hd - nd == 64 && (nd % 64) == 0, "Invalid RoPE config");
    const auto pdt = positions.scalar_type();
    TORCH_CHECK(pdt == at::kInt || pdt == at::kLong, "positions must be int32 or int64");
    const bool pos_is_i64 = (pdt == at::kLong);
    at::Tensor cs_f32;
    RopeCacheArg cs_arg{};
    if (cos_sin_cache.scalar_type() == at::kFloat) {
        cs_arg = RopeCacheArg{cos_sin_cache.data_ptr<float>(), cos_sin_cache.size(0)};
    } else {
        cs_f32 = cos_sin_cache.to(at::kFloat).contiguous();
        cs_arg = RopeCacheArg{cs_f32.data_ptr<float>(), cs_f32.size(0)};
    }

    ScaleDesc sd{};
    const bool is_e8m0 = parse_scale_desc(weight_scale, N, K, sd);
    const c10::cuda::CUDAGuard guard(qr_fp8.device());
    at::Tensor q_out = at::empty({T, N / hd, hd}, qr_fp8.options().dtype(at::kBFloat16));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor w_al_dyn, sc_al_dyn;
    const void* w_tma_ptr = weight.data_ptr();
    ScaleDesc sd_eff = sd;
    bool use_ws_e8 = false;
    if (is_e8m0) {
        TORCH_CHECK(sd.bn_shift >= 5 && (sd.bk_shift == 5 || sd.bk_shift == 7),
                    "attn_wqb_rope_from_fp8 requires block_n >= 32 and block_k in {32, 128}");
        auto aligned = align_e8m0_weight_k128(
            weight.data_ptr(), sd, N, K, weight.options(), w_al_dyn, sc_al_dyn, stream);
        w_tma_ptr = aligned.first;
        sd_eff = aligned.second;
        use_ws_e8 = true;
    } else if (sd.is_transposed_k128) {
        use_ws_e8 = true;
    } else {
        TORCH_CHECK(sd.bn_shift == 7 && sd.bk_shift == 7,
                    "attn_wqb_rope_from_fp8 requires pre-aligned K128 or 128x128 FP32 scales");
        use_ws_e8 = false;
    }

    const CUtensorMap amap = make_fp8_tma_map(qr_fp8.data_ptr(), T, K, 64, 128);
    const CUtensorMap wmap = make_fp8_tma_map(w_tma_ptr, N, K, 64, 128);
    const auto* a_sc = reinterpret_cast<const std::uint32_t*>(qr_scales.data_ptr());
    auto* q_ptr = reinterpret_cast<std::uint16_t*>(q_out.data_ptr());

    auto dispatch = [&](auto ws_e8_tag) {
        constexpr bool WS_E8 = decltype(ws_e8_tag)::value;
        if (N >= 8192) {
            if (T <= 64) {
                launch_wqb_ws_inst<64, 64, 5, WS_E8, true, 3, true, false, false, false>(
                    amap, wmap, a_sc, sd_eff, q_ptr, positions.data_ptr(), pos_is_i64, cs_arg, T, T_aligned, N, K, hd, nd, stream);
            } else if (T <= 128) {
                launch_wqb_ws_inst<64, 128, 5, WS_E8, true, 3, true, false, false, false>(
                    amap, wmap, a_sc, sd_eff, q_ptr, positions.data_ptr(), pos_is_i64, cs_arg, T, T_aligned, N, K, hd, nd, stream);
            } else if (T <= 256 && (N % 256) == 0) {
                launch_wqb_ws_inst<64, 256, 4, WS_E8, true, 3, true, false, false, false>(
                    amap, wmap, a_sc, sd_eff, q_ptr, positions.data_ptr(), pos_is_i64, cs_arg, T, T_aligned, N, K, hd, nd, stream);
            } else if (T >= 4096 && (N % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WQB")) {
                launch_wqb_ws_inst<128, 128, 5, WS_E8, true, 3, true, false, false, true>(
                    amap, wmap, a_sc, sd_eff, q_ptr, positions.data_ptr(), pos_is_i64, cs_arg, T, T_aligned, N, K, hd, nd, stream);
            } else {
                launch_wqb_ws_inst<128, 128, 5, WS_E8, true, 3, true, false, false, false>(
                    amap, wmap, a_sc, sd_eff, q_ptr, positions.data_ptr(), pos_is_i64, cs_arg, T, T_aligned, N, K, hd, nd, stream);
            }
        } else {
            if (T <= 256) {
                launch_wqb_ws_inst<64, 64, 5, WS_E8, true, 3, true, false, false, false>(
                    amap, wmap, a_sc, sd_eff, q_ptr, positions.data_ptr(), pos_is_i64, cs_arg, T, T_aligned, N, K, hd, nd, stream);
            } else if (T <= 384) {
                launch_wqb_ws_inst<64, 128, 4, WS_E8, true, 3, true, true, false, false>(
                    amap, wmap, a_sc, sd_eff, q_ptr, positions.data_ptr(), pos_is_i64, cs_arg, T, T_aligned, N, K, hd, nd, stream);
            } else if (T >= 4096 && (N % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WQB")) {
                launch_wqb_ws_inst<128, 128, 5, WS_E8, true, 3, true, false, false, true>(
                    amap, wmap, a_sc, sd_eff, q_ptr, positions.data_ptr(), pos_is_i64, cs_arg, T, T_aligned, N, K, hd, nd, stream);
            } else {
                launch_wqb_ws_inst<128, 128, 5, WS_E8, true, 3, true, false, false, false>(
                    amap, wmap, a_sc, sd_eff, q_ptr, positions.data_ptr(), pos_is_i64, cs_arg, T, T_aligned, N, K, hd, nd, stream);
            }
        }
    };
    if (use_ws_e8) dispatch(std::true_type{});
    else dispatch(std::false_type{});
    return q_out;
}

}  // namespace keel_deepseek_v41
