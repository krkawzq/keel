#include "attn_proj_common.cuh"
#include "attn_proj_gemv.cuh"
#include "attn_proj_mma.cuh"
#include "attn_proj_ops.h"
#include "attn_proj_qgmma_skinny.cuh"
#include "attn_proj_qgmma_ws.cuh"
#include "attn_proj_wgmma.cuh"
#include "attn_proj_wo_fused.cuh"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>

namespace keel_deepseek_v41::attn_proj {

namespace {

inline int align_up_int(int v, int a) {
    return ((v + a - 1) / a) * a;
}

// L2-resident static buffers for small-T GEMV & MXFP8 staging.
inline constexpr int kStaticWoMaxT = 512;
__device__ alignas(128) std::uint8_t g_wo_a_act_fp8[kStaticWoMaxT * 8192];     // 4 MiB L2-hot staging (T <= 512)
__device__ alignas(128) std::uint32_t g_wo_a_act_scales[64 * kStaticWoMaxT];   // 128 KiB
__device__ alignas(128) std::uint8_t g_wo_z_fp8[kStaticWoMaxT * 4096];         // 2 MiB L2-hot intermediate z
__device__ alignas(128) std::uint32_t g_wo_z_scales[32 * kStaticWoMaxT];       // 64 KiB
__device__ alignas(128) std::uint16_t g_wo_gemv_z[32 * 2048];                  // 128 KiB FP16 z for small-T MMA/GEMV
__device__ std::uint32_t g_wo_fuse_bar_counter = 0;
__device__ std::uint32_t g_wo_fuse_bar_gen = 0;

std::array<AttnProjScratchSlot, kMaxScratchDevices>& wo_a_act_pool() {
    static auto* pool = new std::array<AttnProjScratchSlot, kMaxScratchDevices>();
    return *pool;
}

std::array<CaptureFp8PoolState, kMaxScratchDevices>& wo_a_capture_pool() {
    static auto* pool = new std::array<CaptureFp8PoolState, kMaxScratchDevices>();
    return *pool;
}

std::array<AttnProjScratchSlot, kMaxScratchDevices>& wo_z_pool() {
    static auto* pool = new std::array<AttnProjScratchSlot, kMaxScratchDevices>();
    return *pool;
}

std::array<StaticScratchOwner, kMaxScratchDevices>& wo_z_static_owners() {
    static auto* owners = new std::array<StaticScratchOwner, kMaxScratchDevices>();
    return *owners;
}

inline constexpr int kMaxWoHandoffDevices = 16;

struct WoAFp8HandoffSlot {
    std::optional<c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> impl;
    std::optional<c10::weak_intrusive_ptr<c10::StorageImpl>> storage_weak;
    const void* bf16_ptr = nullptr;
    bool has_version = false;
    std::uint32_t version = 0;
    int T = 0;
    int K = 0;
    int T_aligned = 0;
    cudaStream_t stream = nullptr;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    bool bf16_written = true;
    std::uint8_t* fp8_ptr = nullptr;
    std::uint32_t* scales_ptr = nullptr;
    at::Tensor fp8_owner;
    at::Tensor scales_owner;
};

std::mutex& wo_a_handoff_mutex() {
    static std::mutex m;
    return m;
}

constexpr std::size_t kMaxWoHandoffEntriesPerDev = 64u;

std::array<std::vector<WoAFp8HandoffSlot>, kMaxWoHandoffDevices>& wo_a_handoff_slots() {
    static auto* slots = new std::array<std::vector<WoAFp8HandoffSlot>, kMaxWoHandoffDevices>();
    return *slots;
}

std::array<std::vector<WoAFp8HandoffSlot>, kMaxWoHandoffDevices>& wo_a_capture_slots() {
    static auto* slots = new std::array<std::vector<WoAFp8HandoffSlot>, kMaxWoHandoffDevices>();
    return *slots;
}

inline bool wo_handoff_is_capture(cudaStreamCaptureStatus cap_status) {
    return cap_status != cudaStreamCaptureStatusNone;
}

inline bool wo_handoff_matches_capture_ctx(
    const WoAFp8HandoffSlot& slot,
    cudaStreamCaptureStatus cap_status,
    unsigned long long cap_id) {
    return slot.cap_status == cap_status && slot.cap_id == cap_id;
}

inline bool wo_handoff_matches_stream_ctx(
    const WoAFp8HandoffSlot& slot,
    cudaStream_t stream,
    cudaStreamCaptureStatus cap_status,
    unsigned long long cap_id) {
    return slot.stream == stream && slot.cap_status == cap_status && slot.cap_id == cap_id;
}

// Storage can outlive the publishing tensor through views. A different
// capture ID gives no information about the lifetime of its readers.
inline std::size_t reclaimable_wo_a_slot(const std::vector<WoAFp8HandoffSlot>& slots) {
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i].bf16_written || slots[i].storage_weak->expired()) return i;
    }
    return slots.size();
}

inline void prune_expired_wo_a_slots(
    std::vector<WoAFp8HandoffSlot>& slots,
    std::vector<at::Tensor>& trash) {
    std::size_t write_idx = 0u;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const bool dead = !slots[i].storage_weak || slots[i].storage_weak->expired();
        if (dead) {
            if (slots[i].fp8_owner.defined()) trash.push_back(std::move(slots[i].fp8_owner));
            if (slots[i].scales_owner.defined()) trash.push_back(std::move(slots[i].scales_owner));
            continue;
        }
        if (write_idx != i) slots[write_idx] = std::move(slots[i]);
        ++write_idx;
    }
    slots.resize(write_idx);
}

std::array<StaticScratchOwner, kMaxWoHandoffDevices>& wo_a_static_owners() {
    static auto* owners = new std::array<StaticScratchOwner, kMaxWoHandoffDevices>();
    return *owners;
}

std::array<StaticScratchOwner, kMaxScratchDevices>& wo_gemv_z_static_owners() {
    static auto* owners = new std::array<StaticScratchOwner, kMaxScratchDevices>();
    return *owners;
}

inline void query_wo_stream_capture(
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

template <int T_PAD, int CHUNKS, int CLUSTER_K, bool IS_E8M0, bool BLOCK_N_GE_32>
void launch_wo_a_inquant_inst(
    const CUtensorMap& wmap,
    const std::uint16_t* attn_ptr,
    const ScaleDesc& sd,
    std::uint8_t* z_fp8,
    std::uint32_t* z_scales,
    int T,
    int T_aligned,
    int N_a,
    int K_group,
    int x_row_stride,
    int R_group,
    cudaStream_t stream) {
    constexpr std::size_t kWScalesBytes = static_cast<std::size_t>(BLOCK_N_GE_32 ? 2 : 64) * CHUNKS * 16u;
    constexpr std::size_t kSmemBytes =
        static_cast<std::size_t>(CHUNKS) * (64u * 128u + T_PAD * 128u) +
        static_cast<std::size_t>(CHUNKS) * T_PAD * 4u +
        kWScalesBytes +
        static_cast<std::size_t>(T_PAD) * 64u * 4u + 2048u;
    const int n_tiles = N_a / 64;
    const dim3 grid(n_tiles * CLUSTER_K, 1, 1);
    const dim3 block(128, 1, 1);
    auto* fn = attn_proj_qgmma_inquant_kernel<
        T_PAD, CHUNKS, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32, true, 4, true, true>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, CLUSTER_K, true,
        wmap, attn_ptr, sd, z_fp8, z_scales, nullptr, false, nullptr,
        T, T_aligned, N_a, K_group, x_row_stride, R_group, 0, 0, 0,
        static_cast<const std::uint16_t*>(nullptr),
        static_cast<const std::uint16_t*>(nullptr),
        static_cast<float*>(nullptr),
        static_cast<std::uint32_t*>(nullptr),
        0.0f);
}

template <int T_PAD, int CHUNKS, int STAGES, int CLUSTER_K, bool IS_E8M0, bool BLOCK_N_GE_32>
void launch_wo_a_skinny_inst(
    const CUtensorMap& wmap,
    const CUtensorMap& amap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint8_t* z_fp8,
    std::uint32_t* z_scales,
    int T,
    int T_aligned,
    int N_a,
    int K_group,
    int R_group,
    cudaStream_t stream) {
    constexpr std::size_t kWScalesBytes = static_cast<std::size_t>(BLOCK_N_GE_32 ? 2 : 64) * CHUNKS * 16u;
    constexpr std::size_t kSmemBytes =
        static_cast<std::size_t>(STAGES) * (64u * 128u + T_PAD * 128u) +
        static_cast<std::size_t>(CHUNKS) * T_PAD * 4u +
        kWScalesBytes +
        static_cast<std::size_t>(T_PAD) * 64u * 4u + 2048u;
    const int n_tiles = N_a / 64;
    const int m_tiles = (T + T_PAD - 1) / T_PAD;
    const dim3 grid(n_tiles * CLUSTER_K, m_tiles, 1);
    const dim3 block(128, 1, 1);
    auto* fn = attn_proj_qgmma_skinny_kernel<
        T_PAD, CHUNKS, STAGES, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32, true, 4, true, true>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, CLUSTER_K, true,
        wmap, amap, a_scales, sd, z_fp8, z_scales, nullptr, false, nullptr,
        T, T_aligned, N_a, K_group, R_group, 0, 0, 0);
}

template <
    int BM,
    int BN,
    int STAGES,
    bool IS_E8M0,
    bool BLOCK_N_GE_32,
    bool ACT_BLK128 = false,
    bool OUT_BLK128 = false,
    bool SINGLE_WG_128 = false,
    bool STREAM_K = false,
    bool CLUSTER_MCAST_A = false>
void launch_wo_a_ws_inst(
    const CUtensorMap& amap,
    const CUtensorMap& bmap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint8_t* z_fp8,
    std::uint32_t* z_scales,
    int T,
    int T_aligned,
    int N_a,
    int K_group,
    int R_group,
    cudaStream_t stream) {
    constexpr int kNumConsWgs =
        SINGLE_WG_128 ? 1 : ((BM == 128 || BN == 128 || BN == 256) ? 2 : 1);
    constexpr int kClusterX = CLUSTER_MCAST_A ? 2 : 1;
    constexpr std::size_t kSmemBytes =
        qgmma_ws_smem_bytes<BM, BN, STAGES, 4, ACT_BLK128, SINGLE_WG_128>();
    const int m_tiles = (T + BM - 1) / BM;
    const int n_tiles = N_a / BN;
    const int eff_units = m_tiles * (n_tiles / kClusterX);
    const int k_chunks = K_group >> 7;
    const dim3 block((1 + kNumConsWgs) * 128, 1, 1);
    if constexpr (STREAM_K) {
        auto* fn = attn_proj_qgmma_ws_sk_kernel<
            BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, true, 4, true, true, ACT_BLK128, OUT_BLK128, SINGLE_WG_128, CLUSTER_MCAST_A>;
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
        int num_ctas = ((total_work < eff_cap) ? total_work : eff_cap) * kClusterX;
        // Snap small/mid-T WO_A Stream-K grids to exact divisors of total_work within 1 CTA/SM
        // so work splits evenly across SMs while leaving resident headroom for side streams:
        // - eff_units in {8, 16}, k_chunks == 32 (T <= 64): 64 CTAs (8-way / 4-way split).
        // - eff_units in {32, 48, 64, 80, 96}, k_chunks == 32 (T = 65..384): 128 CTAs (exact 8..24 chunks/CTA).
        if constexpr (!CLUSTER_MCAST_A) {
            if ((eff_units == 16 || eff_units == 8) && k_chunks == 32 && num_ctas > 64) {
                num_ctas = 64;
            } else if ((eff_units == 32 || eff_units == 48 || eff_units == 64 ||
                        eff_units == 80 || eff_units == 96) &&
                       k_chunks == 32 && num_ctas > 128) {
                num_ctas = 128;
            }
        }
        launch_sm90_kernel(
            fn, dim3(num_ctas, 1, 1), block, kSmemBytes, stream, kClusterX, true,
            amap, bmap, a_scales, sd, z_fp8, z_scales, nullptr, false, nullptr,
            T, T_aligned, N_a, K_group, R_group, 0, 0, 0, sk_partials, sk_ready);
    } else {
        auto* fn = attn_proj_qgmma_ws_kernel<
            BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, true, 4, true, true, ACT_BLK128, OUT_BLK128, SINGLE_WG_128, CLUSTER_MCAST_A>;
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
            amap, bmap, a_scales, sd, z_fp8, z_scales, nullptr, false, nullptr,
            T, T_aligned, N_a, K_group, R_group, 0, 0, 0);
    }
}

template <int T_PAD, int CHUNKS, int STAGES, int CLUSTER_K, bool IS_E8M0, bool BLOCK_N_GE_32, bool OUT_FP32>
void launch_wo_b_skinny_inst(
    const CUtensorMap& wmap,
    const CUtensorMap& amap,
    const std::uint32_t* z_scales,
    const ScaleDesc& sd,
    void* out_ptr,
    int T,
    int T_aligned,
    int N_b,
    int K_b,
    cudaStream_t stream) {
    constexpr int kEpi = OUT_FP32 ? 1 : 0;
    constexpr std::size_t kWScalesBytes = static_cast<std::size_t>(BLOCK_N_GE_32 ? 2 : 64) * CHUNKS * 16u;
    constexpr std::size_t kSmemBytes =
        static_cast<std::size_t>(STAGES) * (64u * 128u + T_PAD * 128u) +
        static_cast<std::size_t>(CHUNKS) * T_PAD * 4u +
        kWScalesBytes +
        static_cast<std::size_t>(T_PAD) * 64u * 4u + 2048u;
    const int n_tiles = N_b / 64;
    const int m_tiles = (T + T_PAD - 1) / T_PAD;
    const dim3 grid(n_tiles * CLUSTER_K, m_tiles, 1);
    const dim3 block(128, 1, 1);
    auto* fn = attn_proj_qgmma_skinny_kernel<
        T_PAD, CHUNKS, STAGES, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32, false, kEpi, true, false>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, CLUSTER_K, true,
        wmap, amap, z_scales, sd, out_ptr, nullptr, nullptr, false, nullptr,
        T, T_aligned, N_b, K_b, N_b, 0, 0, 0);
}

template <
    int BM,
    int BN,
    int STAGES,
    bool IS_E8M0,
    bool BLOCK_N_GE_32,
    bool OUT_FP32,
    bool ACT_BLK128 = false,
    bool SINGLE_WG_128 = false,
    bool STREAM_K = false,
    bool CLUSTER_MCAST_A = false>
void launch_wo_b_ws_inst(
    const CUtensorMap& amap,
    const CUtensorMap& bmap,
    const std::uint32_t* z_scales,
    const ScaleDesc& sd,
    void* out_ptr,
    int T,
    int T_aligned,
    int N_b,
    int K_b,
    cudaStream_t stream) {
    constexpr int kEpi = OUT_FP32 ? 1 : 0;
    constexpr int kNumConsWgs =
        SINGLE_WG_128 ? 1 : ((BM == 128 || BN == 128 || BN == 256) ? 2 : 1);
    constexpr int kClusterX = CLUSTER_MCAST_A ? 2 : 1;
    constexpr std::size_t kSmemBytes =
        qgmma_ws_smem_bytes<BM, BN, STAGES, kEpi, ACT_BLK128, SINGLE_WG_128>();
    const int m_tiles = (T + BM - 1) / BM;
    const int n_tiles = N_b / BN;
    const int eff_units = m_tiles * (n_tiles / kClusterX);
    const int k_chunks = K_b >> 7;
    const dim3 block((1 + kNumConsWgs) * 128, 1, 1);
    if constexpr (STREAM_K) {
        auto* fn = attn_proj_qgmma_ws_sk_kernel<
            BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, false, kEpi, true, false, ACT_BLK128, false, SINGLE_WG_128, CLUSTER_MCAST_A>;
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
            amap, bmap, z_scales, sd, out_ptr, nullptr, nullptr, false, nullptr,
            T, T_aligned, N_b, K_b, N_b, 0, 0, 0, sk_partials, sk_ready);
    } else {
        auto* fn = attn_proj_qgmma_ws_kernel<
            BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, false, kEpi, true, false, ACT_BLK128, false, SINGLE_WG_128, CLUSTER_MCAST_A>;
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
            amap, bmap, z_scales, sd, out_ptr, nullptr, nullptr, false, nullptr,
            T, T_aligned, N_b, K_b, N_b, 0, 0, 0);
    }
}

enum class WoAA128O128Mode {
    kSk64x128,
    kNonSk64x128,
    kDefault128x128,
};

WoAA128O128Mode choose_wo_a_a128_o128_mode(int T, int N_a, bool from_fp8) {
    const char* env = std::getenv("KEEL_DEEPSEEK_V41_WO_A_64X128_MAX_T");
    if (env && env[0]) {
        const int max_t = std::atoi(env);
        if (T <= 256) return WoAA128O128Mode::kSk64x128;
        if (T <= max_t || (T <= 512 && N_a <= 1024)) return WoAA128O128Mode::kNonSk64x128;
        return WoAA128O128Mode::kDefault128x128;
    }
    if (T <= 384) return WoAA128O128Mode::kSk64x128;
    if ((T <= 512 && N_a <= 1024) || (from_fp8 && T <= 512)) return WoAA128O128Mode::kNonSk64x128;
    return WoAA128O128Mode::kDefault128x128;
}

template <bool IS_E8M0_A>
void launch_wo_a(
    const at::Tensor& attn_out,
    const at::Tensor& wo_a_weight,
    const std::uint16_t* attn_ptr,
    const ScaleDesc& sd_a,
    std::uint8_t* z_fp8,
    std::uint32_t* z_scales,
    int T,
    int T_aligned,
    int G_local,
    int R_group,
    int K_group,
    bool act_blk128,
    bool out_blk128,
    bool forbid_bf16_read,
    cudaStream_t stream) {
    TORCH_CHECK(K_group == 4096, "attn_wo_ab expects K_group=4096, got ", K_group);
    const int N_a = G_local * R_group;
    const int x_row_stride = G_local * K_group;

    // Pre-aligned TP4 (G=2) bypasses skinny MXFP8 for T=17..32; TP8 (G=1) keeps skinny up to T=64 (0.65x BF16).
    const bool prealigned_a = (!IS_E8M0_A && sd_a.is_transposed_k128);
    const bool use_skinny_a = (G_local == 1) ? (T <= 64) : ((!prealigned_a) && (T <= 32));
    const bool act_blk128_a = (!use_skinny_a) &&
        (prealigned_a
             ? true
             : (act_blk128 &&
                (IS_E8M0_A ? (T > 64 && sd_a.bn_shift >= 5 && (sd_a.bk_shift == 5 || sd_a.bk_shift == 7))
                           : (sd_a.bk_shift == 7 && sd_a.bn_shift == 7))));

    at::Tensor wa_al_dyn, sca_al_dyn;
    const void* wa_tma_ptr = wo_a_weight.data_ptr();
    ScaleDesc sda_eff = sd_a;
    if constexpr (IS_E8M0_A) {
        if (act_blk128_a) {
            auto aligned = align_e8m0_weight_k128(
                wo_a_weight.data_ptr(), sd_a, N_a, K_group, wo_a_weight.options(), wa_al_dyn, sca_al_dyn, stream);
            wa_tma_ptr = aligned.first;
            sda_eff = aligned.second;
        }
    }

    // Check if SparseMLA already produced K128 FP8 + scales directly in its epilogue!
    at::Tensor a_fp8_dyn, a_sc_dyn;
    std::uint8_t* a_fp8_ptr = nullptr;
    std::uint32_t* a_sc_ptr = nullptr;
    const int dev_idx = attn_out.device().index();
    bool reused_mla_fp8 = false;
    if (act_blk128_a) {
        reused_mla_fp8 = consume_wo_a_fp8_handoff(
            dev_idx, attn_out, T, x_row_stride, T_aligned, stream, a_fp8_ptr, a_sc_ptr, a_fp8_dyn, a_sc_dyn);
    }

    if (!reused_mla_fp8) {
        TORCH_CHECK(
            !forbid_bf16_read && !has_unwritten_bf16_wo_a_handoff(dev_idx, attn_out, stream),
            "SparseMLA CTX_FP8_BLK128 (fp8_only) handoff was not consumed by WO_A (act_blk128_a=",
            act_blk128_a, ", T=", T, ", forbid_bf16_read=", forbid_bf16_read,
            "); refusing to read unwritten BF16 buffer");
        TORCH_CHECK(attn_ptr != nullptr, "WO_A BF16 fallback pointer is null");
        invalidate_wo_a_fp8_handoff(dev_idx, stream);
        prepare_wo_a_fp8_buffers(
            dev_idx, T, x_row_stride, T_aligned, stream, attn_out.options(), a_fp8_ptr, a_sc_ptr, a_fp8_dyn, a_sc_dyn);

        // CTA-aware mid-T vs wide K128 quant dispatch with upstream PDL_WAIT disabled
        // (eliminates SM-squatting PDL stalls after SparseMLA while keeping PDL_TRIGGER=true
        // for WO_A weight prefetch!).
        if (act_blk128_a) {
            const int wide_ctas = (x_row_stride / 256) * ((T_aligned + 15) / 16);
            if (T <= 512 && wide_ctas < 264) {
                const dim3 q_grid(x_row_stride / 128, (T_aligned + 7) / 8, 1);
                launch_sm90_kernel(
                    fp8_quant_act_128_mid_t_kernel<true, false>, q_grid, dim3(128, 1, 1), 0, stream, 1, false,
                    attn_ptr, a_fp8_ptr, a_sc_ptr, T, x_row_stride, T_aligned);
            } else {
                const dim3 q_grid(x_row_stride / 256, (T_aligned + 15) / 16, 1);
                launch_sm90_kernel(
                    fp8_quant_act_128_kernel<true, false>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
                    attn_ptr, a_fp8_ptr, a_sc_ptr, T, x_row_stride, T_aligned);
            }
        } else if (T > 64) {
            const dim3 q_grid(x_row_stride / 256, (T_aligned + 15) / 16, 1);
            launch_sm90_kernel(
                mxfp8_quant_act_wide_kernel<true, false>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
                attn_ptr, a_fp8_ptr, a_sc_ptr, T, x_row_stride, T_aligned);
        } else {
            const int q_grid_y = use_skinny_a ? ((T + 7) / 8) : (T_aligned / 8);
            const dim3 q_grid(x_row_stride / 128, q_grid_y, 1);
            launch_sm90_kernel(
                mxfp8_quant_act_kernel<true, false>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
                attn_ptr, a_fp8_ptr, a_sc_ptr, T, x_row_stride, T_aligned);
        }
    }

    const CUtensorMap wmap_a = make_fp8_tma_map(wa_tma_ptr, N_a, K_group, 64, 128);
    const bool blk_ge_32 = (sd_a.bn_shift >= 5);

    auto dispatch = [&](auto blk_tag) {
        constexpr bool BLK = decltype(blk_tag)::value;
        if (use_skinny_a) {
            if (G_local == 1) {
                if (T <= 8) {
                    const CUtensorMap amap = make_fp8_tma_map(a_fp8_ptr, T, x_row_stride, 8, 128);
                    launch_wo_a_skinny_inst<8, 4, 4, 8, IS_E8M0_A, BLK>(wmap_a, amap, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                } else if (T <= 16) {
                    const CUtensorMap amap = make_fp8_tma_map(a_fp8_ptr, T, x_row_stride, 16, 128);
                    launch_wo_a_skinny_inst<16, 4, 4, 8, IS_E8M0_A, BLK>(wmap_a, amap, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                } else if (T <= 32) {
                    const CUtensorMap amap = make_fp8_tma_map(a_fp8_ptr, T, x_row_stride, 32, 128);
                    launch_wo_a_skinny_inst<32, 4, 4, 8, IS_E8M0_A, BLK>(wmap_a, amap, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                } else {
                    const CUtensorMap amap = make_fp8_tma_map(a_fp8_ptr, T, x_row_stride, 64, 128);
                    launch_wo_a_skinny_inst<64, 4, 4, 8, IS_E8M0_A, BLK>(wmap_a, amap, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                }
            } else {
                if (T <= 8) {
                    const CUtensorMap amap = make_fp8_tma_map(a_fp8_ptr, T, x_row_stride, 8, 128);
                    launch_wo_a_skinny_inst<8, 4, 4, 8, IS_E8M0_A, BLK>(wmap_a, amap, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                } else if (T <= 16) {
                    const CUtensorMap amap = make_fp8_tma_map(a_fp8_ptr, T, x_row_stride, 16, 128);
                    launch_wo_a_skinny_inst<16, 4, 4, 8, IS_E8M0_A, BLK>(wmap_a, amap, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                } else {
                    const CUtensorMap amap = make_fp8_tma_map(a_fp8_ptr, T, x_row_stride, 32, 128);
                    launch_wo_a_skinny_inst<32, 8, 8, 4, IS_E8M0_A, BLK>(wmap_a, amap, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                }
            }
            return;
        }

        const CUtensorMap amap = make_fp8_tma_map(a_fp8_ptr, T, x_row_stride, 64, 128);
        auto dispatch_ws = [&](auto ws_e8_tag, auto act128_tag, auto out128_tag) {
            constexpr bool WS_E8 = decltype(ws_e8_tag)::value;
            constexpr bool A128 = decltype(act128_tag)::value;
            constexpr bool O128 = decltype(out128_tag)::value;
            if constexpr (O128) {
                if constexpr (A128) {
                    const WoAA128O128Mode mode = choose_wo_a_a128_o128_mode(T, N_a, false);
                    if (mode == WoAA128O128Mode::kSk64x128) {
                        // Stream-K on 64x128 SINGLE_WG (2 CTAs/SM, snapped to 64/128 CTAs) fills SMs
                        // while leaving 1+ resident CTA/SM headroom for concurrent side-stream mixes.
                        launch_wo_a_ws_inst<64, 128, 4, WS_E8, BLK, true, true, true, true, false>(
                            amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                    } else if (mode == WoAA128O128Mode::kNonSk64x128) {
                        launch_wo_a_ws_inst<64, 128, 4, WS_E8, BLK, true, true, true, false, false>(
                            amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                    } else if (T >= 4096 && (N_a % 256) == 0 && (R_group % 256) == 0 &&
                               attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WO_A")) {
                        launch_wo_a_ws_inst<128, 128, 5, WS_E8, BLK, true, true, false, false, true>(
                            amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                    } else {
                        launch_wo_a_ws_inst<128, 128, 5, WS_E8, BLK, true, true, false, false, false>(
                            amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                    }
                } else {
                    if (T <= 128 || (T <= 256 && N_a <= 1024)) {
                        launch_wo_a_ws_inst<128, 128, 5, WS_E8, BLK, false, true, false, true, false>(
                            amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                    } else if (T <= 512 && N_a <= 1024) {
                        launch_wo_a_ws_inst<128, 128, 5, WS_E8, BLK, false, true, false, false, false>(
                            amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                    } else if (T >= 4096 && (N_a % 256) == 0 && (R_group % 256) == 0 &&
                               attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WO_A")) {
                        launch_wo_a_ws_inst<128, 128, 5, WS_E8, BLK, false, true, false, false, true>(
                            amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                    } else {
                        launch_wo_a_ws_inst<128, 128, 5, WS_E8, BLK, false, true, false, false, false>(
                            amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                    }
                }
            } else {
                if (T <= 64) {
                    launch_wo_a_ws_inst<64, 64, 5, WS_E8, BLK, A128, false, false, true, false>(
                        amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                } else if (T <= 192) {
                    launch_wo_a_ws_inst<64, 64, 5, WS_E8, BLK, A128, false, false, false, false>(
                        amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                } else if ((T % 128) != 0 && T <= 384) {
                    if constexpr (A128) {
                        launch_wo_a_ws_inst<64, 128, 4, WS_E8, BLK, true, false, true, true, false>(
                            amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                    } else {
                        launch_wo_a_ws_inst<64, 128, 5, WS_E8, BLK, false, false, false, true, false>(
                            amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                    }
                } else {
                    launch_wo_a_ws_inst<128, 128, 5, WS_E8, BLK, A128, false, false, true, false>(
                        amap, wmap_a, a_sc_ptr, sda_eff, z_fp8, z_scales, T, T_aligned, N_a, K_group, R_group, stream);
                }
            }
        };
        if constexpr (BLK) {
            if (prealigned_a) {
                if (out_blk128) dispatch_ws(std::true_type{}, std::true_type{}, std::true_type{});
                else dispatch_ws(std::true_type{}, std::true_type{}, std::false_type{});
            } else if (act_blk128_a && out_blk128) {
                dispatch_ws(std::integral_constant<bool, IS_E8M0_A>{}, std::true_type{}, std::true_type{});
            } else if (act_blk128_a && !out_blk128) {
                dispatch_ws(std::integral_constant<bool, IS_E8M0_A>{}, std::true_type{}, std::false_type{});
            } else if (!act_blk128_a && out_blk128) {
                dispatch_ws(std::integral_constant<bool, IS_E8M0_A>{}, std::false_type{}, std::true_type{});
            } else {
                dispatch_ws(std::integral_constant<bool, IS_E8M0_A>{}, std::false_type{}, std::false_type{});
            }
        } else {
            if (out_blk128) dispatch_ws(std::integral_constant<bool, IS_E8M0_A>{}, std::false_type{}, std::true_type{});
            else dispatch_ws(std::integral_constant<bool, IS_E8M0_A>{}, std::false_type{}, std::false_type{});
        }
    };

    if constexpr (IS_E8M0_A) {
        if (blk_ge_32) {
            dispatch(std::integral_constant<bool, true>{});
        } else {
            dispatch(std::integral_constant<bool, false>{});
        }
    } else {
        dispatch(std::integral_constant<bool, true>{});
    }
}

template <bool IS_E8M0_B, bool OUT_FP32>
void launch_wo_b(
    const at::Tensor& wo_b_weight,
    const std::uint8_t* z_fp8,
    const std::uint32_t* z_scales,
    const ScaleDesc& sd_b,
    void* out_ptr,
    int T,
    int T_aligned,
    int N_b,
    int K_b,
    bool act_blk128,
    cudaStream_t stream) {
    TORCH_CHECK(K_b == 2048 || K_b == 1024, "attn_wo_ab expects wo_b K in {1024, 2048}, got ", K_b);
    const bool prealigned_b = (!IS_E8M0_B && sd_b.is_transposed_k128);
    const bool blk_ge_32 = (sd_b.bn_shift >= 5);
    at::Tensor wb_al_dyn, scb_al_dyn;
    const void* wb_tma_ptr = wo_b_weight.data_ptr();
    ScaleDesc sdb_eff = sd_b;
    if constexpr (IS_E8M0_B) {
        if (act_blk128 && blk_ge_32) {
            auto aligned = align_e8m0_weight_k128(
                wo_b_weight.data_ptr(), sd_b, N_b, K_b, wo_b_weight.options(), wb_al_dyn, scb_al_dyn, stream);
            wb_tma_ptr = aligned.first;
            sdb_eff = aligned.second;
        }
    }
    const CUtensorMap wmap_b = make_fp8_tma_map(wb_tma_ptr, N_b, K_b, 64, 128);

    auto dispatch = [&](auto blk_tag) {
        constexpr bool BLK = decltype(blk_tag)::value;
        if (!act_blk128 && T <= 8 && K_b == 2048) {
            const CUtensorMap amap = make_fp8_tma_map(z_fp8, T, K_b, 8, 128);
            launch_wo_b_skinny_inst<8, 4, 4, 4, IS_E8M0_B, BLK, OUT_FP32>(wmap_b, amap, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
        } else if (!act_blk128 && T <= 16 && K_b == 2048) {
            const CUtensorMap amap = make_fp8_tma_map(z_fp8, T, K_b, 16, 128);
            launch_wo_b_skinny_inst<16, 4, 4, 4, IS_E8M0_B, BLK, OUT_FP32>(wmap_b, amap, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
        } else if (!act_blk128 && T <= 8 && K_b == 1024) {
            const CUtensorMap amap = make_fp8_tma_map(z_fp8, T, K_b, 8, 128);
            launch_wo_b_skinny_inst<8, 8, 4, 1, IS_E8M0_B, BLK, OUT_FP32>(wmap_b, amap, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
        } else if (!act_blk128 && T <= 16 && K_b == 1024) {
            const CUtensorMap amap = make_fp8_tma_map(z_fp8, T, K_b, 16, 128);
            launch_wo_b_skinny_inst<16, 8, 4, 1, IS_E8M0_B, BLK, OUT_FP32>(wmap_b, amap, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
        } else {
            const CUtensorMap amap = make_fp8_tma_map(z_fp8, T, K_b, 64, 128);
            auto dispatch_ws = [&](auto ws_e8_tag, auto b128_tag) {
                constexpr bool WS_E8 = decltype(ws_e8_tag)::value;
                constexpr bool B128 = decltype(b128_tag)::value;
                if constexpr (B128) {
                    if (T <= 64) {
                        // 64x64 1WG (80 CTAs, 2 CTAs/SM): zero wasted padding WG for T <= 64.
                        launch_wo_b_ws_inst<64, 64, 5, WS_E8, BLK, OUT_FP32, true, false, false, false>(
                            amap, wmap_b, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
                    } else if (T <= 128) {
                        launch_wo_b_ws_inst<128, 64, 5, WS_E8, BLK, OUT_FP32, true, false, false, false>(
                            amap, wmap_b, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
                    } else if (T >= 4096 && (N_b % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WO_B")) {
                        launch_wo_b_ws_inst<128, 128, 5, WS_E8, BLK, OUT_FP32, true, false, false, true>(
                            amap, wmap_b, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
                    } else {
                        launch_wo_b_ws_inst<128, 128, 5, WS_E8, BLK, OUT_FP32, true, false, false, false>(
                            amap, wmap_b, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
                    }
                } else {
                    const bool use_sk = (K_b >= 2048 && T > 384);
                    if (T <= 64) {
                        launch_wo_b_ws_inst<64, 64, 5, WS_E8, BLK, OUT_FP32, false, false, false, false>(
                            amap, wmap_b, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
                    } else if (T <= 384 && ((T % 128) != 0 || T <= 192)) {
                        launch_wo_b_ws_inst<64, 128, 5, WS_E8, BLK, OUT_FP32, false, false, false, false>(
                            amap, wmap_b, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
                    } else if (use_sk && T < 8192) {
                        launch_wo_b_ws_inst<128, 128, 5, WS_E8, BLK, OUT_FP32, false, false, true, false>(
                            amap, wmap_b, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
                    } else if (T >= 4096 && (N_b % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WO_B")) {
                        launch_wo_b_ws_inst<128, 128, 5, WS_E8, BLK, OUT_FP32, false, false, false, true>(
                            amap, wmap_b, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
                    } else {
                        launch_wo_b_ws_inst<128, 128, 5, WS_E8, BLK, OUT_FP32, false, false, false, false>(
                            amap, wmap_b, z_scales, sdb_eff, out_ptr, T, T_aligned, N_b, K_b, stream);
                    }
                }
            };
            if constexpr (BLK) {
                if (prealigned_b && act_blk128) {
                    dispatch_ws(std::true_type{}, std::true_type{});
                } else if (act_blk128) {
                    dispatch_ws(std::integral_constant<bool, IS_E8M0_B>{}, std::true_type{});
                } else {
                    dispatch_ws(std::integral_constant<bool, IS_E8M0_B>{}, std::false_type{});
                }
            } else {
                dispatch_ws(std::integral_constant<bool, IS_E8M0_B>{}, std::false_type{});
            }
        }
    };

    if constexpr (IS_E8M0_B) {
        if (blk_ge_32) {
            dispatch(std::integral_constant<bool, true>{});
        } else {
            dispatch(std::integral_constant<bool, false>{});
        }
    } else {
        dispatch(std::integral_constant<bool, true>{});
    }
}

}  // namespace

void prepare_wo_a_fp8_buffers(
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
            wo_a_capture_pool(), device, T, K, T_aligned, stream, fp8_out, scales_out)) {
        fp8_owner_out = at::Tensor();
        scales_owner_out = at::Tensor();
        return;
    }
    const bool allow_static = (T <= kStaticWoMaxT && T_aligned <= kStaticWoMaxT && K <= 8192 &&
                               device >= 0 && device < kMaxWoHandoffDevices &&
                               allow_static_scratch_for_stream(wo_a_static_owners()[device], stream));
    if (allow_static) {
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&fp8_out), g_wo_a_act_fp8) == cudaSuccess);
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&scales_out), g_wo_a_act_scales) == cudaSuccess);
        fp8_owner_out = at::Tensor();
        scales_owner_out = at::Tensor();
    } else {
        alloc_or_reuse_fp8_scratch(
            wo_a_act_pool(), device, T, K, T_aligned, 8192,
            stream, opts, fp8_out, scales_out, fp8_owner_out, scales_owner_out);
    }
}

void publish_wo_a_fp8_handoff(
    int device,
    const at::Tensor& attn_bf16,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    std::uint8_t* fp8_ptr,
    std::uint32_t* scales_ptr,
    at::Tensor fp8_owner,
    at::Tensor scales_owner,
    bool bf16_written) {
    if (device < 0 || device >= kMaxWoHandoffDevices || !attn_bf16.defined()) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    query_wo_stream_capture(stream, cap_status, cap_id);
    const bool capturing = wo_handoff_is_capture(cap_status);
    const auto* impl_ptr = attn_bf16.unsafeGetTensorImpl();
    const void* bf16_data_ptr = attn_bf16.data_ptr();
    const bool has_ver = impl_ptr->version_counter().enabled();
    const std::uint32_t ver = has_ver ? impl_ptr->version_counter().current_version() : 0u;
    std::vector<at::Tensor> trash;
    std::vector<c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> impl_trash;
    bool table_full = false;
    std::size_t live_unwritten = 0u;
    auto slot_matches_key = [&](const WoAFp8HandoffSlot& s) -> bool {
        if (s.bf16_ptr == bf16_data_ptr) return true;
        if (!s.impl.has_value() || s.impl->expired()) return false;
        auto locked = s.impl->lock();
        if (!locked) return false;
        const bool same_impl = (locked.get() == impl_ptr);
        impl_trash.push_back(std::move(locked));
        return same_impl;
    };
    if (bf16_written && !has_ver && !capturing) {
        {
            const std::lock_guard<std::mutex> lock(wo_a_handoff_mutex());
            auto& slots = wo_a_handoff_slots()[device];
            prune_expired_wo_a_slots(slots, trash);
            prune_expired_wo_a_slots(wo_a_capture_slots()[device], trash);
            std::size_t write_idx = 0u;
            for (std::size_t i = 0; i < slots.size(); ++i) {
                const bool same_ctx = wo_handoff_matches_stream_ctx(slots[i], stream, cap_status, cap_id);
                const bool same_key = slot_matches_key(slots[i]);
                if (same_key) {
                    if (slots[i].fp8_owner.defined()) trash.push_back(std::move(slots[i].fp8_owner));
                    if (slots[i].scales_owner.defined()) trash.push_back(std::move(slots[i].scales_owner));
                    continue;
                }
                if (same_ctx) {
                    if (slots[i].fp8_owner.defined()) trash.push_back(std::move(slots[i].fp8_owner));
                    if (slots[i].scales_owner.defined()) trash.push_back(std::move(slots[i].scales_owner));
                    if (slots[i].bf16_written) continue;
                    // Preserve unwritten BF16 guard as a tombstone so a later WO_A(old_key)
                    // cannot fall back to reading unwritten BF16 memory.
                    slots[i].fp8_ptr = nullptr;
                    slots[i].scales_ptr = nullptr;
                }
                if (write_idx != i) slots[write_idx] = std::move(slots[i]);
                ++write_idx;
            }
            slots.resize(write_idx);
        }
        return;
    }
    if (bf16_written && !has_ver && capturing) {
        // Under inference_mode during capture, do not hand off FP8 pointers without version
        // tracking, but still record a capture-scoped BF16-written marker for this key.
        fp8_ptr = nullptr;
        scales_ptr = nullptr;
        if (fp8_owner.defined()) trash.push_back(std::move(fp8_owner));
        if (scales_owner.defined()) trash.push_back(std::move(scales_owner));
    }
    {
        const std::lock_guard<std::mutex> lock(wo_a_handoff_mutex());
        auto& slots = capturing ? wo_a_capture_slots()[device] : wo_a_handoff_slots()[device];
        prune_expired_wo_a_slots(slots, trash);
        if (!capturing) {
            prune_expired_wo_a_slots(wo_a_capture_slots()[device], trash);
        }
        std::size_t target_idx = slots.size();
        std::size_t write_idx = 0u;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const bool same_cap = wo_handoff_matches_capture_ctx(slots[i], cap_status, cap_id);
            const bool same_ctx = wo_handoff_matches_stream_ctx(slots[i], stream, cap_status, cap_id);
            const bool same_key = same_cap && slot_matches_key(slots[i]);
            if (same_key) {
                if (slots[i].fp8_owner.defined()) trash.push_back(std::move(slots[i].fp8_owner));
                if (slots[i].scales_owner.defined()) trash.push_back(std::move(slots[i].scales_owner));
                if (target_idx == slots.size()) {
                    target_idx = write_idx;
                    if (write_idx != i) slots[write_idx] = std::move(slots[i]);
                    ++write_idx;
                }
                continue;
            }
            if (same_ctx) {
                if (slots[i].fp8_owner.defined()) trash.push_back(std::move(slots[i].fp8_owner));
                if (slots[i].scales_owner.defined()) trash.push_back(std::move(slots[i].scales_owner));
                if (!capturing && slots[i].bf16_written) {
                    if (target_idx == slots.size()) {
                        target_idx = write_idx;
                        if (write_idx != i) slots[write_idx] = std::move(slots[i]);
                        ++write_idx;
                    }
                    continue;
                }
                // Detach overwritten FP8 scratch while keeping unwritten tombstones and
                // capture-scoped BF16-written markers intact.
                slots[i].fp8_ptr = nullptr;
                slots[i].scales_ptr = nullptr;
            }
            if (write_idx != i) slots[write_idx] = std::move(slots[i]);
            ++write_idx;
        }
        slots.resize(write_idx);
        if (target_idx >= slots.size()) {
            if (slots.size() >= kMaxWoHandoffEntriesPerDev) {
                const auto evict = reclaimable_wo_a_slot(slots);
                if (evict >= slots.size()) {
                    table_full = true;
                    live_unwritten = slots.size();
                    if (fp8_owner.defined()) trash.push_back(std::move(fp8_owner));
                    if (scales_owner.defined()) trash.push_back(std::move(scales_owner));
                } else {
                    if (slots[evict].fp8_owner.defined()) trash.push_back(std::move(slots[evict].fp8_owner));
                    if (slots[evict].scales_owner.defined()) trash.push_back(std::move(slots[evict].scales_owner));
                    slots.erase(slots.begin() + static_cast<std::ptrdiff_t>(evict));
                    slots.emplace_back();
                    target_idx = slots.size() - 1u;
                }
            } else {
                slots.emplace_back();
                target_idx = slots.size() - 1u;
            }
        }
        if (!table_full) {
            auto& slot = slots[target_idx];
            slot.impl.emplace(attn_bf16.getIntrusivePtr());
            slot.storage_weak.emplace(attn_bf16.storage().getWeakStorageImpl());
            slot.bf16_ptr = bf16_data_ptr;
            slot.has_version = has_ver;
            slot.version = ver;
            slot.T = T;
            slot.K = K;
            slot.T_aligned = T_aligned;
            slot.stream = stream;
            slot.cap_status = cap_status;
            slot.cap_id = cap_id;
            slot.bf16_written = bf16_written;
            slot.fp8_ptr = fp8_ptr;
            slot.scales_ptr = scales_ptr;
            slot.fp8_owner = std::move(fp8_owner);
            slot.scales_owner = std::move(scales_owner);
        }
    }
    TORCH_CHECK(
        !table_full,
        "attn_proj WO_A FP8 handoff table full with ", live_unwritten,
        " live unconsumed FP8-only records; refusing silent eviction");
}

bool consume_wo_a_fp8_handoff(
    int device,
    const at::Tensor& attn_bf16,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    std::uint8_t*& fp8_out,
    std::uint32_t*& scales_out,
    at::Tensor& fp8_owner_out,
    at::Tensor& scales_owner_out) {
    if (device < 0 || device >= kMaxWoHandoffDevices || !attn_bf16.defined()) return false;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    query_wo_stream_capture(stream, cap_status, cap_id);
    const bool capturing = wo_handoff_is_capture(cap_status);
    const auto* impl_ptr = attn_bf16.unsafeGetTensorImpl();
    const bool has_ver = impl_ptr->version_counter().enabled();
    const std::uint32_t ver = has_ver ? impl_ptr->version_counter().current_version() : 0u;
    std::vector<c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> impl_trash;
    const std::lock_guard<std::mutex> lock(wo_a_handoff_mutex());
    auto& slots = capturing ? wo_a_capture_slots()[device] : wo_a_handoff_slots()[device];
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto& slot = slots[i];
        if (slot.fp8_ptr == nullptr || slot.scales_ptr == nullptr) continue;
        if (!wo_handoff_matches_stream_ctx(slot, stream, cap_status, cap_id)) continue;
        if (!slot.impl.has_value() || slot.impl->expired()) continue;
        auto locked = slot.impl->lock();
        if (!locked) continue;
        const bool same_impl = (locked.get() == impl_ptr);
        impl_trash.push_back(std::move(locked));
        const bool match =
            same_impl &&
            slot.bf16_ptr == attn_bf16.data_ptr() &&
            slot.has_version == has_ver &&
            (has_ver ? (slot.version == ver) : !slot.bf16_written) &&
            slot.T == T &&
            slot.K == K &&
            slot.T_aligned == T_aligned;
        if (!match) continue;
        fp8_out = slot.fp8_ptr;
        scales_out = slot.scales_ptr;
        fp8_owner_out = std::move(slot.fp8_owner);
        scales_owner_out = std::move(slot.scales_owner);
        if (!capturing && slot.bf16_written) {
            slots.erase(slots.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            // Single-use FP8 handoff is consumed; preserve the unwritten-BF16 tombstone (and any
            // capture-scoped BF16-written marker) so a second WO_A call cannot read unwritten BF16.
            slot.fp8_ptr = nullptr;
            slot.scales_ptr = nullptr;
        }
        return true;
    }
    return false;
}

bool has_unwritten_bf16_wo_a_handoff(int device, const at::Tensor& attn_bf16, cudaStream_t stream) {
    if (device < 0 || device >= kMaxWoHandoffDevices || !attn_bf16.defined()) return false;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    query_wo_stream_capture(stream, cap_status, cap_id);
    const bool capturing = wo_handoff_is_capture(cap_status);
    const auto* impl_ptr = attn_bf16.unsafeGetTensorImpl();
    const void* data_ptr = attn_bf16.data_ptr();
    // Version changes invalidate FP8 freshness but cannot prove a full BF16 write.
    const auto matches = [&](const WoAFp8HandoffSlot& slot) {
        if (!slot.storage_weak || slot.storage_weak->expired()) return false;
        return slot.bf16_ptr == data_ptr ||
               (slot.impl && slot.impl->_unsafe_get_target() == impl_ptr);
    };
    const std::lock_guard<std::mutex> lock(wo_a_handoff_mutex());
    if (capturing) {
        for (const auto& slot : wo_a_capture_slots()[device]) {
            if (wo_handoff_matches_capture_ctx(slot, cap_status, cap_id) && matches(slot)) {
                return !slot.bf16_written;
            }
        }
    }
    for (const auto& slot : wo_a_handoff_slots()[device]) {
        if (!slot.bf16_written && matches(slot)) return true;
    }
    return false;
}

void mark_wo_a_bf16_written(int device, const at::Tensor& attn_bf16, cudaStream_t stream) {
    if (device < 0 || device >= kMaxWoHandoffDevices || !attn_bf16.defined()) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    query_wo_stream_capture(stream, cap_status, cap_id);
    const bool capturing = wo_handoff_is_capture(cap_status);
    const auto* impl_ptr = attn_bf16.unsafeGetTensorImpl();
    const void* data_ptr = attn_bf16.data_ptr();
    const bool has_ver = impl_ptr->version_counter().enabled();
    const std::uint32_t ver = has_ver ? impl_ptr->version_counter().current_version() : 0u;
    std::vector<at::Tensor> trash;
    std::vector<c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> impl_trash;
    {
        const std::lock_guard<std::mutex> lock(wo_a_handoff_mutex());
        if (!capturing) {
            auto& slots = wo_a_handoff_slots()[device];
            prune_expired_wo_a_slots(slots, trash);
            prune_expired_wo_a_slots(wo_a_capture_slots()[device], trash);
            std::size_t write_idx = 0u;
            for (std::size_t i = 0; i < slots.size(); ++i) {
                bool same_key = (slots[i].bf16_ptr == data_ptr);
                if (!same_key && slots[i].impl.has_value() && !slots[i].impl->expired()) {
                    auto locked = slots[i].impl->lock();
                    if (locked) {
                        same_key = (locked.get() == impl_ptr);
                        impl_trash.push_back(std::move(locked));
                    }
                }
                if (same_key) {
                    if (slots[i].fp8_owner.defined()) trash.push_back(std::move(slots[i].fp8_owner));
                    if (slots[i].scales_owner.defined()) trash.push_back(std::move(slots[i].scales_owner));
                    continue;
                }
                if (write_idx != i) slots[write_idx] = std::move(slots[i]);
                ++write_idx;
            }
            slots.resize(write_idx);
            return;
        }
        // During CUDA Graph capture, do not mutate eager tombstones (the captured write has not
        // executed yet). Record a capture-scoped BF16-written marker for this capture context.
        auto& cap_slots = wo_a_capture_slots()[device];
        prune_expired_wo_a_slots(cap_slots, trash);
        std::size_t target_idx = cap_slots.size();
        std::size_t write_idx = 0u;
        for (std::size_t i = 0; i < cap_slots.size(); ++i) {
            const bool same_cap = wo_handoff_matches_capture_ctx(cap_slots[i], cap_status, cap_id);
            bool same_key = false;
            if (same_cap) {
                same_key = (cap_slots[i].bf16_ptr == data_ptr);
                if (!same_key && cap_slots[i].impl.has_value() && !cap_slots[i].impl->expired()) {
                    auto locked = cap_slots[i].impl->lock();
                    if (locked) {
                        same_key = (locked.get() == impl_ptr);
                        impl_trash.push_back(std::move(locked));
                    }
                }
            }
            if (same_key) {
                if (cap_slots[i].fp8_owner.defined()) trash.push_back(std::move(cap_slots[i].fp8_owner));
                if (cap_slots[i].scales_owner.defined()) trash.push_back(std::move(cap_slots[i].scales_owner));
                if (target_idx == cap_slots.size()) {
                    target_idx = write_idx;
                    if (write_idx != i) cap_slots[write_idx] = std::move(cap_slots[i]);
                    ++write_idx;
                }
                continue;
            }
            if (write_idx != i) cap_slots[write_idx] = std::move(cap_slots[i]);
            ++write_idx;
        }
        cap_slots.resize(write_idx);
        if (target_idx >= cap_slots.size()) {
            if (cap_slots.size() >= kMaxWoHandoffEntriesPerDev) {
                const auto evict = reclaimable_wo_a_slot(cap_slots);
                TORCH_CHECK(evict < cap_slots.size(),
                            "attn_proj WO_A BF16 marker table full with ",
                            cap_slots.size(), " live FP8-only records");
                auto& old = cap_slots[evict];
                if (old.fp8_owner.defined()) trash.push_back(std::move(old.fp8_owner));
                if (old.scales_owner.defined()) trash.push_back(std::move(old.scales_owner));
                cap_slots.erase(cap_slots.begin() + static_cast<std::ptrdiff_t>(evict));
            }
            cap_slots.emplace_back();
            target_idx = cap_slots.size() - 1u;
        }
        auto& slot = cap_slots[target_idx];
        slot.impl.emplace(attn_bf16.getIntrusivePtr());
        slot.storage_weak.emplace(attn_bf16.storage().getWeakStorageImpl());
        slot.bf16_ptr = data_ptr;
        slot.has_version = has_ver;
        slot.version = ver;
        slot.T = 0;
        slot.K = 0;
        slot.T_aligned = 0;
        slot.stream = stream;
        slot.cap_status = cap_status;
        slot.cap_id = cap_id;
        slot.bf16_written = true;
        slot.fp8_ptr = nullptr;
        slot.scales_ptr = nullptr;
        slot.fp8_owner = at::Tensor();
        slot.scales_owner = at::Tensor();
    }
}

void invalidate_wo_a_fp8_handoff(int device, cudaStream_t stream) {
    if (device < 0 || device >= kMaxWoHandoffDevices) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    query_wo_stream_capture(stream, cap_status, cap_id);
    const bool capturing = wo_handoff_is_capture(cap_status);
    std::vector<at::Tensor> trash;
    {
        const std::lock_guard<std::mutex> lock(wo_a_handoff_mutex());
        auto& slots = capturing ? wo_a_capture_slots()[device] : wo_a_handoff_slots()[device];
        prune_expired_wo_a_slots(slots, trash);
        std::size_t write_idx = 0u;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (wo_handoff_matches_stream_ctx(slots[i], stream, cap_status, cap_id)) {
                if (slots[i].fp8_owner.defined()) trash.push_back(std::move(slots[i].fp8_owner));
                if (slots[i].scales_owner.defined()) trash.push_back(std::move(slots[i].scales_owner));
                if (!capturing && slots[i].bf16_written) {
                    continue;
                }
                // Demote to tombstone (or preserve capture-scoped BF16-written marker) while
                // detaching the invalidated FP8 scratch pointers.
                slots[i].fp8_ptr = nullptr;
                slots[i].scales_ptr = nullptr;
            }
            if (write_idx != i) slots[write_idx] = std::move(slots[i]);
            ++write_idx;
        }
        slots.resize(write_idx);
    }
}

}  // namespace keel_deepseek_v41::attn_proj

namespace keel_deepseek_v41 {

at::Tensor attn_wo_ab_small_t_op(
    const at::Tensor& attn_out,
    const at::Tensor& wo_a_weight,
    const at::Tensor& wo_a_scale,
    const at::Tensor& wo_b_weight,
    const at::Tensor& wo_b_scale,
    bool out_fp32,
    bool act_blk128) {
    using namespace attn_proj;
    TORCH_CHECK(attn_out.is_cuda() && wo_a_weight.is_cuda() && wo_b_weight.is_cuda(),
                "Tensors must be on CUDA");
    TORCH_CHECK(attn_out.scalar_type() == at::kBFloat16, "attn_out must be BF16");
    TORCH_CHECK(wo_a_weight.scalar_type() == at::kFloat8_e4m3fn &&
                wo_b_weight.scalar_type() == at::kFloat8_e4m3fn,
                "wo_a_weight and wo_b_weight must be float8_e4m3fn");
    const bool attn_is_zero_stride_sentinel =
        (attn_out.dim() == 3 && attn_out.stride(0) == 0 && attn_out.stride(1) == 0 && attn_out.stride(2) == 0);
    cudaStream_t check_stream = at::cuda::getCurrentCUDAStream(attn_out.device().index()).stream();
    const bool has_unwritten_handoff =
        has_unwritten_bf16_wo_a_handoff(attn_out.device().index(), attn_out, check_stream);
    if (attn_is_zero_stride_sentinel) {
        TORCH_CHECK(
            has_unwritten_handoff,
            "attn_wo_ab_small_t: zero-stride sentinel attn_out requires an active FP8-only handoff "
            "from sparse_mla_forward");
    }
    const bool forbid_bf16_read = attn_is_zero_stride_sentinel || has_unwritten_handoff;
    TORCH_CHECK((attn_out.is_contiguous() || attn_is_zero_stride_sentinel) &&
                    wo_a_weight.is_contiguous() && wo_b_weight.is_contiguous(),
                "Inputs must be contiguous");
    TORCH_CHECK(attn_out.dim() == 3, "attn_out must be 3D [T, H_local, head_dim] or [T, G_local, K_group]");
    TORCH_CHECK(wo_b_weight.dim() == 2, "wo_b_weight must be 2D [hidden_size, G_local * o_lora_rank]");

    const int T = static_cast<int>(attn_out.size(0));
    const int attn_flat_k = static_cast<int>(attn_out.size(1) * attn_out.size(2));
    TORCH_CHECK(T >= 1, "attn_wo_ab requires T >= 1, got ", T);

    int G_local = 0;
    int R_group = 0;
    int K_group = 0;
    if (wo_a_weight.dim() == 3) {
        G_local = static_cast<int>(wo_a_weight.size(0));
        R_group = static_cast<int>(wo_a_weight.size(1));
        K_group = static_cast<int>(wo_a_weight.size(2));
    } else if (wo_a_weight.dim() == 2) {
        K_group = static_cast<int>(wo_a_weight.size(1));
        TORCH_CHECK(K_group > 0 && (attn_flat_k % K_group) == 0,
                    "attn_out flattened dim (", attn_flat_k, ") must be divisible by wo_a K (", K_group, ")");
        G_local = attn_flat_k / K_group;
        const int total_r = static_cast<int>(wo_a_weight.size(0));
        TORCH_CHECK(G_local > 0 && (total_r % G_local) == 0,
                    "wo_a N (", total_r, ") must be divisible by G_local (", G_local, ")");
        R_group = total_r / G_local;
    } else {
        TORCH_CHECK(false, "wo_a_weight must be 2D or 3D, got ", wo_a_weight.dim(), "D");
    }

    const int N_a = G_local * R_group;
    const int N_b = static_cast<int>(wo_b_weight.size(0));
    const int K_b = static_cast<int>(wo_b_weight.size(1));

    TORCH_CHECK(G_local * K_group == attn_flat_k,
                "attn_out flattened dim (", attn_flat_k, ") != G_local * K_group (", G_local * K_group, ")");
    TORCH_CHECK(K_b == N_a, "wo_b K (", K_b, ") != G_local * o_lora_rank (", N_a, ")");
    TORCH_CHECK(R_group % 128 == 0 && N_b % 128 == 0, "R_group and N_b must be multiples of 128");

    ScaleDesc sd_a{};
    ScaleDesc sd_b{};
    const bool is_e8m0_a = parse_scale_desc(wo_a_scale, N_a, K_group, sd_a);
    const bool is_e8m0_b = parse_scale_desc(wo_b_scale, N_b, K_b, sd_b);

    const c10::cuda::CUDAGuard guard(attn_out.device());
    at::Tensor out = at::empty(
        {T, N_b},
        attn_out.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const auto* attn_ptr = reinterpret_cast<const std::uint16_t*>(attn_out.data_ptr());
    void* out_ptr = out.data_ptr();

    // Single-Kernel Persistent 2-Phase 512-CTA HFMA2 Fused WO_AB.
    // Pre-aligned K128 weights switch to the 2-kernel W8A16 MMA path at T=4; UE8M0 keeps T<=4 on fused GEMV.
    const int gemv_dev = attn_out.device().index();
    const bool allow_static_gemv_z =
        (gemv_dev >= 0 && gemv_dev < kMaxScratchDevices &&
         allow_static_scratch_for_stream(wo_gemv_z_static_owners()[gemv_dev], stream));
    const int tp4_gemv_max = (is_e8m0_a || is_e8m0_b) ? 4 : 3;
    const bool use_fused_gemv = ((N_a == 2048 && T <= tp4_gemv_max) || (N_a == 1024 && T <= 2));
    if (!forbid_bf16_read && use_fused_gemv && N_b == 5120 && K_group == 4096 &&
        (N_a == 1024 || N_a == 2048) && K_b == N_a) {
        std::uint16_t* z_fp16 = nullptr;
        std::uint32_t* bar_cnt = nullptr;
        std::uint32_t* bar_gen = nullptr;
        at::Tensor z_owner, bar_owner;
        if (allow_static_gemv_z) {
            TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&z_fp16), g_wo_gemv_z) == cudaSuccess);
            TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&bar_cnt), g_wo_fuse_bar_counter) == cudaSuccess);
            TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&bar_gen), g_wo_fuse_bar_gen) == cudaSuccess);
        } else {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            const bool is_cap =
                (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
            const auto dev_opts = attn_out.options();
            if (is_cap || gemv_dev < 0 || gemv_dev >= kMaxScratchDevices) {
                z_owner = at::empty({4 * 2048}, dev_opts.dtype(at::kShort));
                bar_owner = at::zeros({2}, dev_opts.dtype(at::kInt));
                z_fp16 = reinterpret_cast<std::uint16_t*>(z_owner.data_ptr<std::int16_t>());
                auto* bp = reinterpret_cast<std::uint32_t*>(bar_owner.data_ptr<std::int32_t>());
                bar_cnt = bp;
                bar_gen = bp + 1;
            } else {
                struct WoGemvStreamBuf {
                    at::Tensor z;
                    at::Tensor bar;
                };
                struct WoGemvStreamTable {
                    std::mutex mu;
                    std::unordered_map<std::uintptr_t, WoGemvStreamBuf> by_stream;
                };
                static auto* tables = new std::array<WoGemvStreamTable, kMaxScratchDevices>();
                auto& tbl = (*tables)[gemv_dev];
                const std::uintptr_t skey = reinterpret_cast<std::uintptr_t>(stream);
                std::lock_guard<std::mutex> lock(tbl.mu);
                auto& entry = tbl.by_stream[skey];
                if (!entry.z.defined()) {
                    entry.z = at::empty({4 * 2048}, dev_opts.dtype(at::kShort));
                    entry.bar = at::zeros({2}, dev_opts.dtype(at::kInt));
                }
                z_fp16 = reinterpret_cast<std::uint16_t*>(entry.z.data_ptr<std::int16_t>());
                auto* bp = reinterpret_cast<std::uint32_t*>(entry.bar.data_ptr<std::int32_t>());
                bar_cnt = bp;
                bar_gen = bp + 1;
            }
        }
        const auto* wa_ptr = reinterpret_cast<const std::uint8_t*>(wo_a_weight.data_ptr());
        const auto* wb_ptr = reinterpret_cast<const std::uint8_t*>(wo_b_weight.data_ptr());

        auto try_launch_gemv = [&](auto tm_tag, auto ea_tag, auto eb_tag, auto fp32_tag, auto tp4_tag) -> bool {
            constexpr int TM = decltype(tm_tag)::value;
            constexpr bool EA = decltype(ea_tag)::value;
            constexpr bool EB = decltype(eb_tag)::value;
            constexpr bool FP32 = decltype(fp32_tag)::value;
            constexpr bool TP4 = decltype(tp4_tag)::value;
            auto* fn = attn_wo_ab_fused_512cta_gemv_kernel<TM, EA, EB, FP32, TP4>;
            static int max_res = 0;
            if (cached_max_resident_ctas(fn, 256, 0, 4, max_res) < 512) return false;
            launch_maybe_pdl(
                fn, dim3(512, 1, 1), dim3(256, 1, 1), 0, stream, true,
                attn_ptr, wa_ptr, sd_a, wb_ptr, sd_b, z_fp16, out_ptr, bar_cnt, bar_gen, T);
            return true;
        };
        auto dispatch_tp = [&](auto tm_tag, auto ea_tag, auto eb_tag, auto fp32_tag) -> bool {
            if (N_a == 2048) return try_launch_gemv(tm_tag, ea_tag, eb_tag, fp32_tag, std::true_type{});
            return try_launch_gemv(tm_tag, ea_tag, eb_tag, fp32_tag, std::false_type{});
        };
        auto dispatch_types = [&](auto tm_tag) -> bool {
            if (is_e8m0_a && is_e8m0_b)
                return out_fp32 ? dispatch_tp(tm_tag, std::true_type{}, std::true_type{}, std::true_type{})
                                : dispatch_tp(tm_tag, std::true_type{}, std::true_type{}, std::false_type{});
            else if (is_e8m0_a && !is_e8m0_b)
                return out_fp32 ? dispatch_tp(tm_tag, std::true_type{}, std::false_type{}, std::true_type{})
                                : dispatch_tp(tm_tag, std::true_type{}, std::false_type{}, std::false_type{});
            else if (!is_e8m0_a && is_e8m0_b)
                return out_fp32 ? dispatch_tp(tm_tag, std::false_type{}, std::true_type{}, std::true_type{})
                                : dispatch_tp(tm_tag, std::false_type{}, std::true_type{}, std::false_type{});
            else
                return out_fp32 ? dispatch_tp(tm_tag, std::false_type{}, std::false_type{}, std::true_type{})
                                : dispatch_tp(tm_tag, std::false_type{}, std::false_type{}, std::false_type{});
        };
        bool launched = false;
        if (T == 1) launched = dispatch_types(std::integral_constant<int, 1>{});
        else if (T == 2) launched = dispatch_types(std::integral_constant<int, 2>{});
        else launched = dispatch_types(std::integral_constant<int, 4>{});
        if (launched) return out;
    }

    // Zero-Cluster, Zero-Quant FP16-Chained MMA WO_A -> L2 FP16 z -> WO_B (T <= 16):
    if (!forbid_bf16_read && T <= 16 && K_group == 4096 && (N_a == 1024 || N_a == 2048) && (K_b % 512 == 0)) {
        at::Tensor z_fp16_dyn;
        std::uint16_t* z_fp16 = nullptr;
        if (allow_static_gemv_z) {
            TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&z_fp16), g_wo_gemv_z) == cudaSuccess);
        } else {
            z_fp16_dyn = at::empty({T, N_a}, attn_out.options().dtype(at::kHalf));
            z_fp16 = reinterpret_cast<std::uint16_t*>(z_fp16_dyn.data_ptr());
        }
        const auto* wa_ptr = reinterpret_cast<const std::uint8_t*>(wo_a_weight.data_ptr());
        const auto* wb_ptr = reinterpret_cast<const std::uint8_t*>(wo_b_weight.data_ptr());
        const bool blk_a = (sd_a.bn_shift >= 5);
        const bool blk_b = (sd_b.bn_shift >= 5);
        const ScratchPtrs no_k5{};

        auto launch_pair = [&](auto tt_tag, auto ea_tag, auto eb_tag, auto fp32_tag) {
            constexpr int TT = decltype(tt_tag)::value;
            constexpr bool EA = decltype(ea_tag)::value;
            constexpr bool EB = decltype(eb_tag)::value;
            constexpr bool FP32 = decltype(fp32_tag)::value;

            if (N_a == 2048) {
                if constexpr (TT == 8) {
                    // TP4 T = 5..8: 128B R2K16 WO_A (hoisted 128K scale + 2 steps -> FP16 z)
                    if (blk_a) {
                        launch_maybe_pdl(
                            attn_proj_mma128b_w8a16_kernel<8, EA, 2, 16, true, false, false, true, true, false, true, false, false, false, true>,
                            dim3(N_a / 16, 1, 1), dim3(16 * 32, 1, 1), 0, stream, true,
                            attn_ptr, wa_ptr, sd_a, z_fp16, nullptr,
                            T, N_a, K_group, attn_flat_k, R_group, 0,
                            static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0,
                            no_k5, static_cast<const std::uint16_t*>(nullptr), static_cast<const std::uint16_t*>(nullptr), 0.0f);
                    } else {
                        launch_maybe_pdl(
                            attn_proj_mma128b_w8a16_kernel<8, EA, 2, 16, true, false, false, true, true, false, false, false, false, false, true>,
                            dim3(N_a / 16, 1, 1), dim3(16 * 32, 1, 1), 0, stream, true,
                            attn_ptr, wa_ptr, sd_a, z_fp16, nullptr,
                            T, N_a, K_group, attn_flat_k, R_group, 0,
                            static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0,
                            no_k5, static_cast<const std::uint16_t*>(nullptr), static_cast<const std::uint16_t*>(nullptr), 0.0f);
                    }
                } else {
                    // TP4 T = 9..32: low-reg 64B R2K16 WO_A (BF16 -> FP16 z)
                    if (blk_a) {
                        launch_maybe_pdl(
                            attn_proj_mma_w8a16_kernel<TT, EA, 2, 16, true, false, false, true, true, false, true, false, false, true>,
                            dim3(N_a / 16, 1, 1), dim3(16 * 32, 1, 1), 0, stream, true,
                            attn_ptr, wa_ptr, sd_a, z_fp16, nullptr,
                            T, N_a, K_group, attn_flat_k, R_group, 0,
                            static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0);
                    } else {
                        launch_maybe_pdl(
                            attn_proj_mma_w8a16_kernel<TT, EA, 2, 16, true, false, false, true, true, false, false, false, false, true>,
                            dim3(N_a / 16, 1, 1), dim3(16 * 32, 1, 1), 0, stream, true,
                            attn_ptr, wa_ptr, sd_a, z_fp16, nullptr,
                            T, N_a, K_group, attn_flat_k, R_group, 0,
                            static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0);
                    }
                }
            } else {
                // TP8 WO_A: 128B-coalesced 1-step (32 warps x 128B = 4096B) -> FP16 z!
                if (blk_a) {
                    launch_maybe_pdl(
                        attn_proj_mma128b_w8a16_kernel<TT, EA, 1, 32, true, false, false, true, true, false, true, false, false, false, true>,
                        dim3(N_a / 8, 1, 1), dim3(32 * 32, 1, 1), 0, stream, true,
                        attn_ptr, wa_ptr, sd_a, z_fp16, nullptr,
                        T, N_a, K_group, attn_flat_k, R_group, 0,
                        static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0,
                        no_k5, static_cast<const std::uint16_t*>(nullptr), static_cast<const std::uint16_t*>(nullptr), 0.0f);
                } else {
                    launch_maybe_pdl(
                        attn_proj_mma128b_w8a16_kernel<TT, EA, 1, 32, true, false, false, true, true, false, false, false, false, false, true>,
                        dim3(N_a / 8, 1, 1), dim3(32 * 32, 1, 1), 0, stream, true,
                        attn_ptr, wa_ptr, sd_a, z_fp16, nullptr,
                        T, N_a, K_group, attn_flat_k, R_group, 0,
                        static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0,
                        no_k5, static_cast<const std::uint16_t*>(nullptr), static_cast<const std::uint16_t*>(nullptr), 0.0f);
                }
            }

            // WO_B: Low-reg 64B R2K8 1-inst FP16-MMA reading FP16 z directly (ZERO X conversion!).
            if (blk_b) {
                launch_maybe_pdl(
                    attn_proj_mma_w8a16_kernel<TT, EB, 2, 8, false, false, FP32, true, false, false, true, true, true, false>,
                    dim3(N_b / 16, 1, 1), dim3(8 * 32, 1, 1), 0, stream, true,
                    z_fp16, wb_ptr, sd_b, out_ptr, nullptr,
                    T, N_b, K_b, K_b, N_b, 0,
                    static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0);
            } else {
                launch_maybe_pdl(
                    attn_proj_mma_w8a16_kernel<TT, EB, 2, 8, false, false, FP32, true, false, false, false, true, true, false>,
                    dim3(N_b / 16, 1, 1), dim3(8 * 32, 1, 1), 0, stream, true,
                    z_fp16, wb_ptr, sd_b, out_ptr, nullptr,
                    T, N_b, K_b, K_b, N_b, 0,
                    static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0);
            }
        };

        auto dispatch_types = [&](auto tt_tag) {
            if (is_e8m0_a && is_e8m0_b) {
                if (out_fp32) launch_pair(tt_tag, std::true_type{}, std::true_type{}, std::true_type{});
                else launch_pair(tt_tag, std::true_type{}, std::true_type{}, std::false_type{});
            } else if (is_e8m0_a && !is_e8m0_b) {
                if (out_fp32) launch_pair(tt_tag, std::true_type{}, std::false_type{}, std::true_type{});
                else launch_pair(tt_tag, std::true_type{}, std::false_type{}, std::false_type{});
            } else if (!is_e8m0_a && is_e8m0_b) {
                if (out_fp32) launch_pair(tt_tag, std::false_type{}, std::true_type{}, std::true_type{});
                else launch_pair(tt_tag, std::false_type{}, std::true_type{}, std::false_type{});
            } else {
                if (out_fp32) launch_pair(tt_tag, std::false_type{}, std::false_type{}, std::true_type{});
                else launch_pair(tt_tag, std::false_type{}, std::false_type{}, std::false_type{});
            }
        };

        if (T <= 8) dispatch_types(std::integral_constant<int, 8>{});
        else dispatch_types(std::integral_constant<int, 16>{});
        return out;
    }

    const int T_aligned = align_up_int(T, 128);
    at::Tensor z_fp8_dyn;
    at::Tensor z_scales_dyn;
    std::uint8_t* z_fp8_ptr = nullptr;
    std::uint32_t* z_scales_ptr = nullptr;

    const int wo_dev = attn_out.device().index();
    if (T <= kStaticWoMaxT && N_a <= 4096 && wo_dev >= 0 && wo_dev < kMaxScratchDevices &&
        allow_static_scratch_for_stream(wo_z_static_owners()[wo_dev], stream)) {
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&z_fp8_ptr), g_wo_z_fp8) == cudaSuccess);
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&z_scales_ptr), g_wo_z_scales) == cudaSuccess);
    } else {
        alloc_or_reuse_fp8_scratch(
            wo_z_pool(), wo_dev, T, N_a, T_aligned, 4096,
            stream, attn_out.options(), z_fp8_ptr, z_scales_ptr, z_fp8_dyn, z_scales_dyn);
    }

    const bool prealigned_a = (!is_e8m0_a && sd_a.is_transposed_k128);
    const bool prealigned_b = (!is_e8m0_b && sd_b.is_transposed_k128);
    const bool use_skinny_a = (G_local == 1) ? (T <= 64) : ((!prealigned_a) && (T <= 32));
    const bool z_blk128 = (!use_skinny_a) &&
        (prealigned_b
             ? true
             : (act_blk128 &&
                (is_e8m0_b ? (T > 64 && sd_b.bn_shift >= 5 && (sd_b.bk_shift == 5 || sd_b.bk_shift == 7))
                           : (sd_b.bk_shift == 7 && sd_b.bn_shift == 7))));

    const std::uint16_t* wo_a_attn_ptr = forbid_bf16_read ? nullptr : attn_ptr;
    if (is_e8m0_a) {
        launch_wo_a<true>(attn_out, wo_a_weight, wo_a_attn_ptr, sd_a, z_fp8_ptr, z_scales_ptr,
                          T, T_aligned, G_local, R_group, K_group, act_blk128, z_blk128, forbid_bf16_read, stream);
    } else {
        launch_wo_a<false>(attn_out, wo_a_weight, wo_a_attn_ptr, sd_a, z_fp8_ptr, z_scales_ptr,
                           T, T_aligned, G_local, R_group, K_group, act_blk128, z_blk128, forbid_bf16_read, stream);
    }

    if (is_e8m0_b) {
        if (out_fp32) {
            launch_wo_b<true, true>(wo_b_weight, z_fp8_ptr, z_scales_ptr, sd_b, out_ptr, T, T_aligned, N_b, K_b, z_blk128, stream);
        } else {
            launch_wo_b<true, false>(wo_b_weight, z_fp8_ptr, z_scales_ptr, sd_b, out_ptr, T, T_aligned, N_b, K_b, z_blk128, stream);
        }
    } else {
        if (out_fp32) {
            launch_wo_b<false, true>(wo_b_weight, z_fp8_ptr, z_scales_ptr, sd_b, out_ptr, T, T_aligned, N_b, K_b, z_blk128, stream);
        } else {
            launch_wo_b<false, false>(wo_b_weight, z_fp8_ptr, z_scales_ptr, sd_b, out_ptr, T, T_aligned, N_b, K_b, z_blk128, stream);
        }
    }

    return out;
}

at::Tensor attn_wo_ab_from_fp8_op(
    const at::Tensor& attn_fp8,
    const at::Tensor& attn_scales,
    const at::Tensor& wo_a_weight,
    const at::Tensor& wo_a_scale,
    const at::Tensor& wo_b_weight,
    const at::Tensor& wo_b_scale,
    bool out_fp32) {
    using namespace attn_proj;
    TORCH_CHECK(attn_fp8.is_cuda() && attn_scales.is_cuda() &&
                wo_a_weight.is_cuda() && wo_a_scale.is_cuda() &&
                wo_b_weight.is_cuda() && wo_b_scale.is_cuda(),
                "Tensors must be on CUDA");
    TORCH_CHECK(attn_fp8.device() == attn_scales.device() &&
                attn_fp8.device() == wo_a_weight.device() &&
                attn_fp8.device() == wo_a_scale.device() &&
                attn_fp8.device() == wo_b_weight.device() &&
                attn_fp8.device() == wo_b_scale.device(),
                "All tensors in attn_wo_ab_from_fp8 must be on the same CUDA device");
    TORCH_CHECK(attn_fp8.scalar_type() == at::kByte || attn_fp8.scalar_type() == at::kFloat8_e4m3fn,
                "attn_fp8 must be uint8 or float8_e4m3fn");
    TORCH_CHECK(attn_scales.scalar_type() == at::kInt || attn_scales.scalar_type() == at::kFloat,
                "attn_scales must be int32 or float32");
    TORCH_CHECK(wo_a_weight.scalar_type() == at::kFloat8_e4m3fn &&
                wo_b_weight.scalar_type() == at::kFloat8_e4m3fn,
                "wo_a_weight and wo_b_weight must be float8_e4m3fn");
    TORCH_CHECK(attn_fp8.is_contiguous() && attn_scales.is_contiguous() &&
                wo_a_weight.is_contiguous() && wo_b_weight.is_contiguous(),
                "Inputs must be contiguous");
    TORCH_CHECK(attn_fp8.dim() == 2 || attn_fp8.dim() == 3,
                "attn_fp8 must be 2D [T, G*4096] or 3D [T, H, 512]");
    TORCH_CHECK(attn_scales.dim() == 2, "attn_scales must be 2D [K_total/128, T_aligned]");
    TORCH_CHECK(wo_b_weight.dim() == 2, "wo_b_weight must be 2D [hidden_size, G_local * o_lora_rank]");
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(attn_fp8.data_ptr()) % 16) == 0,
                "attn_fp8 data pointer must be 16-byte aligned for TMA");
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(attn_scales.data_ptr()) % 4) == 0,
                "attn_scales data pointer must be 4-byte aligned");

    const int T = static_cast<int>(attn_fp8.size(0));
    TORCH_CHECK(T >= 1, "attn_fp8 must have T >= 1, got T=", T);
    const int attn_flat_k = static_cast<int>(attn_fp8.numel() / T);
    const int T_aligned = static_cast<int>(attn_scales.size(1));
    const int expected_t_aligned = align_up_int(T, 128);
    TORCH_CHECK(attn_flat_k >= 128 && (attn_flat_k % 128) == 0, "Invalid attn_fp8 shape");
    TORCH_CHECK(attn_scales.size(0) == attn_flat_k / 128 && T_aligned == expected_t_aligned,
                "attn_scales shape mismatch: expected [", attn_flat_k / 128, ", ", expected_t_aligned, "]");

    int G_local = 0, R_group = 0, K_group = 0;
    if (wo_a_weight.dim() == 3) {
        G_local = static_cast<int>(wo_a_weight.size(0));
        R_group = static_cast<int>(wo_a_weight.size(1));
        K_group = static_cast<int>(wo_a_weight.size(2));
    } else if (wo_a_weight.dim() == 2) {
        K_group = static_cast<int>(wo_a_weight.size(1));
        TORCH_CHECK(K_group > 0 && (attn_flat_k % K_group) == 0, "attn_flat_k not divisible by K_group");
        G_local = attn_flat_k / K_group;
        const int total_r = static_cast<int>(wo_a_weight.size(0));
        TORCH_CHECK(G_local > 0 && (total_r % G_local) == 0, "wo_a N not divisible by G_local");
        R_group = total_r / G_local;
    } else {
        TORCH_CHECK(false, "wo_a_weight must be 2D or 3D");
    }

    const int N_a = G_local * R_group;
    const int N_b = static_cast<int>(wo_b_weight.size(0));
    const int K_b = static_cast<int>(wo_b_weight.size(1));
    TORCH_CHECK(G_local > 0 && R_group > 0 && N_b > 0, "G_local, R_group, N_b must be positive");
    TORCH_CHECK(K_group == 4096 && G_local * K_group == attn_flat_k && K_b == N_a,
                "attn_wo_ab_from_fp8 shape mismatch");
    TORCH_CHECK(R_group % 128 == 0 && N_b % 128 == 0, "R_group and N_b must be multiples of 128");

    ScaleDesc sd_a{}, sd_b{};
    const bool is_e8m0_a = parse_scale_desc(wo_a_scale, N_a, K_group, sd_a);
    const bool is_e8m0_b = parse_scale_desc(wo_b_scale, N_b, K_b, sd_b);

    const c10::cuda::CUDAGuard guard(attn_fp8.device());
    at::Tensor out = at::empty({T, N_b}, attn_fp8.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor z_fp8_dyn, z_scales_dyn;
    std::uint8_t* z_fp8_ptr = nullptr;
    std::uint32_t* z_scales_ptr = nullptr;
    const int wo_fp8_dev = attn_fp8.device().index();
    if (T <= kStaticWoMaxT && T_aligned <= kStaticWoMaxT && N_a <= 4096 &&
        wo_fp8_dev >= 0 && wo_fp8_dev < kMaxScratchDevices &&
        allow_static_scratch_for_stream(wo_z_static_owners()[wo_fp8_dev], stream)) {
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&z_fp8_ptr), g_wo_z_fp8) == cudaSuccess);
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&z_scales_ptr), g_wo_z_scales) == cudaSuccess);
    } else {
        alloc_or_reuse_fp8_scratch(
            wo_z_pool(), wo_fp8_dev, T, N_a, T_aligned, 4096,
            stream, attn_fp8.options(), z_fp8_ptr, z_scales_ptr, z_fp8_dyn, z_scales_dyn);
    }

    at::Tensor wa_al_dyn, sca_al_dyn;
    const void* wa_tma_ptr = wo_a_weight.data_ptr();
    ScaleDesc sda_eff = sd_a;
    bool use_ws_e8_a = false;
    if (is_e8m0_a) {
        TORCH_CHECK(sd_a.bn_shift >= 5 && (sd_a.bk_shift == 5 || sd_a.bk_shift == 7),
                    "attn_wo_ab_from_fp8 requires block_n >= 32 and block_k in {32, 128} for wo_a");
        auto aligned = align_e8m0_weight_k128(
            wo_a_weight.data_ptr(), sd_a, N_a, K_group, wo_a_weight.options(), wa_al_dyn, sca_al_dyn, stream);
        wa_tma_ptr = aligned.first;
        sda_eff = aligned.second;
        use_ws_e8_a = true;
    } else if (sd_a.is_transposed_k128) {
        use_ws_e8_a = true;
    } else {
        TORCH_CHECK(sd_a.bn_shift == 7 && sd_a.bk_shift == 7,
                    "attn_wo_ab_from_fp8 requires pre-aligned K128 or 128x128 FP32 wo_a_scale");
        use_ws_e8_a = false;
    }

    const CUtensorMap amap = make_fp8_tma_map(attn_fp8.data_ptr(), T, attn_flat_k, 64, 128);
    const CUtensorMap wmap_a = make_fp8_tma_map(wa_tma_ptr, N_a, K_group, 64, 128);
    const auto* a_sc_ptr = reinterpret_cast<const std::uint32_t*>(attn_scales.data_ptr());

    auto dispatch_wo_a = [&](auto ws_e8_tag) {
        constexpr bool WS_E8 = decltype(ws_e8_tag)::value;
        const WoAA128O128Mode mode = choose_wo_a_a128_o128_mode(T, N_a, true);
        if (mode == WoAA128O128Mode::kSk64x128) {
            launch_wo_a_ws_inst<64, 128, 4, WS_E8, true, true, true, true, true, false>(
                amap, wmap_a, a_sc_ptr, sda_eff, z_fp8_ptr, z_scales_ptr, T, T_aligned, N_a, K_group, R_group, stream);
        } else if (mode == WoAA128O128Mode::kNonSk64x128) {
            launch_wo_a_ws_inst<64, 128, 4, WS_E8, true, true, true, true, false, false>(
                amap, wmap_a, a_sc_ptr, sda_eff, z_fp8_ptr, z_scales_ptr, T, T_aligned, N_a, K_group, R_group, stream);
        } else if (T >= 4096 && (N_a % 256) == 0 && (R_group % 256) == 0 &&
                   attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WO_A")) {
            launch_wo_a_ws_inst<128, 128, 5, WS_E8, true, true, true, false, false, true>(
                amap, wmap_a, a_sc_ptr, sda_eff, z_fp8_ptr, z_scales_ptr, T, T_aligned, N_a, K_group, R_group, stream);
        } else {
            launch_wo_a_ws_inst<128, 128, 5, WS_E8, true, true, true, false, false, false>(
                amap, wmap_a, a_sc_ptr, sda_eff, z_fp8_ptr, z_scales_ptr, T, T_aligned, N_a, K_group, R_group, stream);
        }
    };
    if (use_ws_e8_a) dispatch_wo_a(std::true_type{});
    else dispatch_wo_a(std::false_type{});

    // Launch WO_B with K128 z_scales (always WS for T >= 1 when consuming K128 z!).
    const bool prealigned_b = (!is_e8m0_b && sd_b.is_transposed_k128);
    at::Tensor wb_al_dyn, scb_al_dyn;
    const void* wb_tma_ptr = wo_b_weight.data_ptr();
    ScaleDesc sdb_eff = sd_b;
    bool use_ws_e8_b = false;
    if (is_e8m0_b) {
        TORCH_CHECK(sd_b.bn_shift >= 5 && (sd_b.bk_shift == 5 || sd_b.bk_shift == 7),
                    "attn_wo_ab_from_fp8 requires block_n >= 32 and block_k in {32, 128} for wo_b");
        auto aligned = align_e8m0_weight_k128(
            wo_b_weight.data_ptr(), sd_b, N_b, K_b, wo_b_weight.options(), wb_al_dyn, scb_al_dyn, stream);
        wb_tma_ptr = aligned.first;
        sdb_eff = aligned.second;
        use_ws_e8_b = true;
    } else if (prealigned_b) {
        use_ws_e8_b = true;
    } else {
        TORCH_CHECK(sd_b.bn_shift == 7 && sd_b.bk_shift == 7,
                    "attn_wo_ab_from_fp8 requires pre-aligned K128 or 128x128 FP32 wo_b_scale");
        use_ws_e8_b = false;
    }

    const CUtensorMap zmap = make_fp8_tma_map(z_fp8_ptr, T, K_b, 64, 128);
    const CUtensorMap wmap_b = make_fp8_tma_map(wb_tma_ptr, N_b, K_b, 64, 128);
    auto dispatch_wo_b = [&](auto ws_e8_tag, auto fp32_tag) {
        constexpr bool WS_E8 = decltype(ws_e8_tag)::value;
        constexpr bool FP32 = decltype(fp32_tag)::value;
        if (T <= 64) {
            launch_wo_b_ws_inst<64, 64, 5, WS_E8, true, FP32, true, false, false, false>(
                zmap, wmap_b, z_scales_ptr, sdb_eff, out.data_ptr(), T, T_aligned, N_b, K_b, stream);
        } else if (T <= 128) {
            launch_wo_b_ws_inst<128, 64, 5, WS_E8, true, FP32, true, false, false, false>(
                zmap, wmap_b, z_scales_ptr, sdb_eff, out.data_ptr(), T, T_aligned, N_b, K_b, stream);
        } else if (T >= 4096 && (N_b % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_WO_B")) {
            launch_wo_b_ws_inst<128, 128, 5, WS_E8, true, FP32, true, false, false, true>(
                zmap, wmap_b, z_scales_ptr, sdb_eff, out.data_ptr(), T, T_aligned, N_b, K_b, stream);
        } else {
            launch_wo_b_ws_inst<128, 128, 5, WS_E8, true, FP32, true, false, false, false>(
                zmap, wmap_b, z_scales_ptr, sdb_eff, out.data_ptr(), T, T_aligned, N_b, K_b, stream);
        }
    };
    if (use_ws_e8_b) {
        if (out_fp32) dispatch_wo_b(std::true_type{}, std::true_type{});
        else dispatch_wo_b(std::true_type{}, std::false_type{});
    } else {
        if (out_fp32) dispatch_wo_b(std::false_type{}, std::true_type{});
        else dispatch_wo_b(std::false_type{}, std::false_type{});
    }

    return out;
}

namespace attn_proj {
namespace {

// Block-scaled FP8 quantization for DeepGEMM grouped wo_a [T, G, D].
// BLOCK_K == 128: 128 threads (4 warps) handle 1 packed_k group (4 blocks = 512 dims).
// BLOCK_K == 32: 128 threads (4 warps) handle 4 packed_k groups (16 blocks = 512 dims).
template <int BLOCK_K, bool TMA_ALIGNED>
__global__ void __launch_bounds__(128) quantize_grouped_bf16_to_fp8_kernel(
    const std::uint16_t* __restrict__ x_in,
    std::uint8_t* __restrict__ q_out,
    void* __restrict__ s_buf,
    int T,
    int G,
    int D,
    int num_blocks,
    int packed_k,
    int tma_t) {
    static_assert(BLOCK_K == 128 || BLOCK_K == 32);
    const int tg = static_cast<int>(blockIdx.x);
    const int t = tg / G;
    const int g = tg - t * G;
    const int tid = static_cast<int>(threadIdx.x);

    if constexpr (BLOCK_K == 128) {
        const int pk = static_cast<int>(blockIdx.y);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int blk = pk * 4 + warp;

        if (t >= T) {
            if constexpr (TMA_ALIGNED) {
                if (tid == 0) {
                    reinterpret_cast<std::int32_t*>(s_buf)[(static_cast<std::int64_t>(g) * packed_k + pk) * tma_t + t] = 0;
                }
            } else {
                if (lane == 0 && blk < num_blocks) {
                    reinterpret_cast<float*>(s_buf)[(static_cast<std::int64_t>(g) * num_blocks + blk) * tma_t + t] = 0.0f;
                }
            }
            return;
        }

        __shared__ std::uint32_t s_e8[4];
        std::uint32_t ue8m0 = 0u;
        if (blk < num_blocks) {
            const std::int64_t base = (static_cast<std::int64_t>(t) * G + g) * D + static_cast<std::int64_t>(blk) * 128 + lane * 4;
            const uint2 raw = *reinterpret_cast<const uint2*>(x_in + base);
            const float v0 = bf16_low_to_f32(raw.x);
            const float v1 = bf16_high_to_f32(raw.x);
            const float v2 = bf16_low_to_f32(raw.y);
            const float v3 = bf16_high_to_f32(raw.y);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const float clamped = fmaxf(amax, 1e-10f);
            const float ratio = clamped * (1.0f / 448.0f);
            const std::uint32_t rbits = __float_as_uint(ratio);
            const std::uint32_t exp_u = (rbits + 0x007fffffu) >> 23;
            const float scale = __uint_as_float(exp_u << 23);
            const float inv_scale = 1.0f / scale;
            const std::uint32_t q4 = cvt_f32x4_to_e4m3x4(v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
            *reinterpret_cast<std::uint32_t*>(q_out + base) = q4;
            ue8m0 = exp_u & 0xffu;
            if constexpr (!TMA_ALIGNED) {
                if (lane == 0) {
                    reinterpret_cast<float*>(s_buf)[(static_cast<std::int64_t>(g) * num_blocks + blk) * tma_t + t] = scale;
                }
            }
        }
        if constexpr (TMA_ALIGNED) {
            if (lane == 0) s_e8[warp] = ue8m0;
            __syncthreads();
            if (tid == 0) {
                const std::int32_t packed = static_cast<std::int32_t>(
                    s_e8[0] | (s_e8[1] << 8) | (s_e8[2] << 16) | (s_e8[3] << 24));
                reinterpret_cast<std::int32_t*>(s_buf)[(static_cast<std::int64_t>(g) * packed_k + pk) * tma_t + t] = packed;
            }
        }
    } else {
        // BLOCK_K == 32: 1 warp = 4 blocks (8 lanes per block, 4 elems/lane = 32 elems/block).
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int pk = static_cast<int>(blockIdx.y) * 4 + warp;
        if (pk >= packed_k) return;

        const int sub_blk = lane >> 3;  // 0..3
        const int sub_lane = lane & 7;  // 0..7
        const int blk = pk * 4 + sub_blk;

        if (t >= T) {
            if constexpr (TMA_ALIGNED) {
                if (lane == 0) {
                    reinterpret_cast<std::int32_t*>(s_buf)[(static_cast<std::int64_t>(g) * packed_k + pk) * tma_t + t] = 0;
                }
            } else {
                if (sub_lane == 0 && blk < num_blocks) {
                    reinterpret_cast<float*>(s_buf)[(static_cast<std::int64_t>(g) * num_blocks + blk) * tma_t + t] = 0.0f;
                }
            }
            return;
        }

        std::uint32_t ue8m0 = 0u;
        if (blk < num_blocks) {
            const std::int64_t base = (static_cast<std::int64_t>(t) * G + g) * D + static_cast<std::int64_t>(blk) * 32 + sub_lane * 4;
            const uint2 raw = *reinterpret_cast<const uint2*>(x_in + base);
            const float v0 = bf16_low_to_f32(raw.x);
            const float v1 = bf16_high_to_f32(raw.x);
            const float v2 = bf16_low_to_f32(raw.y);
            const float v3 = bf16_high_to_f32(raw.y);
            const unsigned sub_mask = 0xffu << (8 * sub_blk);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
            const float clamped = fmaxf(amax, 1e-10f);
            const float ratio = clamped * (1.0f / 448.0f);
            const std::uint32_t rbits = __float_as_uint(ratio);
            const std::uint32_t exp_u = (rbits + 0x007fffffu) >> 23;
            const float scale = __uint_as_float(exp_u << 23);
            const float inv_scale = 1.0f / scale;
            const std::uint32_t q4 = cvt_f32x4_to_e4m3x4(v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
            *reinterpret_cast<std::uint32_t*>(q_out + base) = q4;
            ue8m0 = exp_u & 0xffu;
            if constexpr (!TMA_ALIGNED) {
                if (sub_lane == 0) {
                    reinterpret_cast<float*>(s_buf)[(static_cast<std::int64_t>(g) * num_blocks + blk) * tma_t + t] = scale;
                }
            }
        }
        if constexpr (TMA_ALIGNED) {
            const std::uint32_t s0 = __shfl_sync(0xffffffffu, ue8m0, 0);
            const std::uint32_t s1 = __shfl_sync(0xffffffffu, ue8m0, 8);
            const std::uint32_t s2 = __shfl_sync(0xffffffffu, ue8m0, 16);
            const std::uint32_t s3 = __shfl_sync(0xffffffffu, ue8m0, 24);
            if (lane == 0) {
                const std::int32_t packed = static_cast<std::int32_t>(
                    s0 | (s1 << 8) | (s2 << 16) | (s3 << 24));
                reinterpret_cast<std::int32_t*>(s_buf)[(static_cast<std::int64_t>(g) * packed_k + pk) * tma_t + t] = packed;
            }
        }
    }
}

}  // namespace
}  // namespace attn_proj

std::tuple<at::Tensor, at::Tensor> quantize_grouped_bf16_to_fp8_op(
    const at::Tensor& grouped_x,
    int64_t block_k,
    bool tma_aligned_scales) {
    using namespace attn_proj;
    TORCH_CHECK(grouped_x.is_cuda() && grouped_x.scalar_type() == at::kBFloat16,
                "quantize_grouped_bf16_to_fp8: grouped_x must be CUDA BF16");
    TORCH_CHECK(grouped_x.dim() == 3 && grouped_x.is_contiguous(),
                "quantize_grouped_bf16_to_fp8: grouped_x must be contiguous 3D [T, G, D]");
    TORCH_CHECK(block_k == 128 || block_k == 32,
                "quantize_grouped_bf16_to_fp8: block_k must be 32 or 128, got ", block_k);

    const int T = static_cast<int>(grouped_x.size(0));
    const int G = static_cast<int>(grouped_x.size(1));
    const int D = static_cast<int>(grouped_x.size(2));
    TORCH_CHECK(D > 0 && (D % block_k == 0),
                "quantize_grouped_bf16_to_fp8: D (", D, ") must be divisible by block_k (", block_k, ")");

    const int num_blocks = D / static_cast<int>(block_k);
    const int packed_k = (num_blocks + 3) / 4;
    const int tma_t = ((T + 3) / 4) * 4;

    const c10::cuda::CUDAGuard guard(grouped_x.device());
    at::Tensor q_out = at::empty({T, G, D}, grouped_x.options().dtype(at::kFloat8_e4m3fn));
    at::Tensor s_buf = tma_aligned_scales
                           ? at::empty({G, packed_k, tma_t}, grouped_x.options().dtype(at::kInt))
                           : at::empty({G, num_blocks, tma_t}, grouped_x.options().dtype(at::kFloat));

    if (T > 0 && G > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        const auto* x_ptr = reinterpret_cast<const std::uint16_t*>(grouped_x.data_ptr());
        auto* q_ptr = reinterpret_cast<std::uint8_t*>(q_out.data_ptr());
        const int grid_y = (block_k == 128) ? packed_k : ((packed_k + 3) / 4);
        const dim3 grid(tma_t * G, grid_y, 1);
        const dim3 block(128, 1, 1);
        if (block_k == 128) {
            if (tma_aligned_scales) {
                quantize_grouped_bf16_to_fp8_kernel<128, true><<<grid, block, 0, stream>>>(
                    x_ptr, q_ptr, s_buf.data_ptr(), T, G, D, num_blocks, packed_k, tma_t);
            } else {
                quantize_grouped_bf16_to_fp8_kernel<128, false><<<grid, block, 0, stream>>>(
                    x_ptr, q_ptr, s_buf.data_ptr(), T, G, D, num_blocks, packed_k, tma_t);
            }
        } else {
            if (tma_aligned_scales) {
                quantize_grouped_bf16_to_fp8_kernel<32, true><<<grid, block, 0, stream>>>(
                    x_ptr, q_ptr, s_buf.data_ptr(), T, G, D, num_blocks, packed_k, tma_t);
            } else {
                quantize_grouped_bf16_to_fp8_kernel<32, false><<<grid, block, 0, stream>>>(
                    x_ptr, q_ptr, s_buf.data_ptr(), T, G, D, num_blocks, packed_k, tma_t);
            }
        }
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "quantize_grouped_bf16_to_fp8 launch failed");
    }

    at::Tensor s_view = s_buf.permute({2, 0, 1}).narrow(0, 0, T);
    return std::make_tuple(q_out, s_view);
}

}  // namespace keel_deepseek_v41
