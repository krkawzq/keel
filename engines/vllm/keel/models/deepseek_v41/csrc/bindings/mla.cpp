// PyTorch operator bindings for SM90a Sparse MLA kernels (`torch.ops.keel_deepseek_v41.*`).

#include "common/keel_deepseek_v41_contract.h"
#ifdef KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ
#include "attn_proj/attn_proj_ops.h"
#endif
#include "mla/mla_views.h"
#include "mla/sparse_mla.h"
#include "mla/sparse_mla_shadow.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>

namespace keel_deepseek_v41 {
namespace {

namespace sm90a = deepseek_v41::kernels::sm90a;

sm90a::SparseMlaMode parse_mode(std::int64_t mode) {
    switch (mode) {
        case static_cast<std::int64_t>(MlaMode::kDecode): return sm90a::SparseMlaMode::decode;
        case static_cast<std::int64_t>(MlaMode::kVerify): return sm90a::SparseMlaMode::verify;
        case static_cast<std::int64_t>(MlaMode::kMtp): return sm90a::SparseMlaMode::mtp;
        case static_cast<std::int64_t>(MlaMode::kPrefill): return sm90a::SparseMlaMode::prefill;
        default: TORCH_CHECK(false, "Invalid Sparse MLA mode: ", mode);
    }
}

sm90a::SparseMlaLongKv parse_long_kv(std::int64_t long_kv) {
    switch (long_kv) {
        case static_cast<std::int64_t>(LongKvKind::kNone): return sm90a::SparseMlaLongKv::none;
        case static_cast<std::int64_t>(LongKvKind::kC1): return sm90a::SparseMlaLongKv::c1;
        case static_cast<std::int64_t>(LongKvKind::kC2): return sm90a::SparseMlaLongKv::c2;
        default: TORCH_CHECK(false, "Invalid Sparse MLA long_kv kind: ", long_kv);
    }
}

inline constexpr std::int64_t kCtxFormFp8Blk128 = 3;
inline constexpr std::int64_t kCtxFormBf16AndFp8Blk128 = 4;

sm90a::SparseMlaCtxForm parse_ctx_form(std::int64_t ctx_form, bool has_fp8_for_grid) {
    switch (ctx_form) {
        case static_cast<std::int64_t>(MlaCtxForm::kBf16Raw):
        case kCtxFormFp8Blk128:
        case kCtxFormBf16AndFp8Blk128:
            return sm90a::SparseMlaCtxForm::bf16_raw;
        case static_cast<std::int64_t>(MlaCtxForm::kFp8):
            return sm90a::SparseMlaCtxForm::fp8;
        case static_cast<std::int64_t>(MlaCtxForm::kBf16Grid):
            return has_fp8_for_grid ? sm90a::SparseMlaCtxForm::both : sm90a::SparseMlaCtxForm::bf16;
        default:
            TORCH_CHECK(false, "Invalid Sparse MLA ctx_form: ", ctx_form);
    }
}

using PreparedPlanKey = std::tuple<
    int,            // device
    std::uint8_t,   // family
    std::uint8_t,   // domain
    std::uint8_t,   // reduce
    int,            // tp
    int,            // rows_per_cta
    int,            // splits
    int,            // stages
    int,            // tile_groups
    int,            // dim_split
    std::uint8_t,   // codec
    int,            // decoders
    std::uint8_t,   // gather
    bool,           // pdl
    bool,           // swa_last
    int,            // head_groups
    bool,           // fused_tail
    bool,           // persistent
    std::uint8_t    // ctx_form
>;

PreparedPlanKey make_prepared_key(int device, const sm90a::SparseMlaPlan& p) {
    return PreparedPlanKey{
        device,
        static_cast<std::uint8_t>(p.family),
        static_cast<std::uint8_t>(p.domain),
        static_cast<std::uint8_t>(p.reduce),
        p.tp,
        p.rows_per_cta,
        p.splits,
        p.stages,
        p.tile_groups,
        p.dim_split,
        static_cast<std::uint8_t>(p.codec),
        p.decoders,
        static_cast<std::uint8_t>(p.gather),
        p.pdl,
        p.swa_last,
        p.head_groups,
        p.fused_tail,
        p.persistent,
        static_cast<std::uint8_t>(p.ctx_form),
    };
}

struct PreparedPlanCacheState {
    std::mutex mutex;
    std::map<PreparedPlanKey, sm90a::SparseMlaPreparedPlan> cache;
    std::atomic<std::int64_t> prepare_calls{0};
    std::atomic<std::int64_t> capture_misses{0};
};

PreparedPlanCacheState& plan_cache_state() {
    static PreparedPlanCacheState state;
    return state;
}

sm90a::SparseMlaPreparedPlan get_or_prepare_plan(
    int device,
    sm90a::SparseMlaMode mode,
    sm90a::SparseMlaLongKv long_kv,
    int tp,
    std::uint32_t max_rows,
    std::uint32_t max_visible,
    sm90a::SparseMlaCtxForm ctx_form,
    cudaStream_t stream,
    std::uint32_t num_requests = 0,
    bool ragged_verify = false,
    std::uint32_t max_rows_per_req = 0) {
    sm90a::SparseMlaKey select_key{};
    select_key.mode = mode;
    select_key.long_kv = long_kv;
    select_key.tp = tp;
    select_key.rows = max_rows;
    select_key.max_visible = max_visible;
    select_key.ctx_form = ctx_form;
    const bool multi_row_mode =
        (mode == sm90a::SparseMlaMode::verify || mode == sm90a::SparseMlaMode::mtp);
    const std::uint32_t inferred_req_rows =
        (num_requests > 0u) ? ((max_rows + num_requests - 1u) / num_requests) : 0u;
    std::uint32_t effective_max_span = inferred_req_rows;
    if (multi_row_mode) {
        if (max_rows_per_req > 0u) {
            effective_max_span = std::max(max_rows_per_req, inferred_req_rows);
        } else if (ragged_verify && mode == sm90a::SparseMlaMode::verify) {
            // Without an explicit upper bound, adaptive Verify spans can reach 1 anchor + 5 drafts = 6 rows.
            effective_max_span = std::max<std::uint32_t>(6u, inferred_req_rows);
        }
        if (effective_max_span >= 2u &&
            (num_requests == 0u || max_rows > num_requests || max_rows_per_req >= 2u || ragged_verify)) {
            select_key.rows_per_req = effective_max_span;
        }
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        stream != nullptr && cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone;

    if (is_capturing && !sm90a::sparse_mla_cluster_capacities_cached(device)) {
        plan_cache_state().capture_misses.fetch_add(1, std::memory_order_relaxed);
        TORCH_CHECK(false,
                    "SparseMLA cluster capacities are uncached during CUDA Graph capture (device=", device,
                    "). Warm plans outside capture before capturing.");
    }

    auto plan_opt = sm90a::select_sparse_mla_cap_plan(select_key);
    TORCH_CHECK(plan_opt.has_value(), "Failed to select Sparse MLA plan for tp=", tp,
                " max_rows=", max_rows, " max_visible=", max_visible);

    // swap_mr templates handle at most rows_per_cta (<= 5) rows per request span.
    // Bypass swap_mr whenever the worst-case span can exceed rows_per_cta or degenerate to 1 row/req.
    if (plan_opt->family == sm90a::SparseMlaFamily::swap_mr) {
        auto make_rows_s16_fallback = [&]() {
            sm90a::SparseMlaPlan fallback{};
            fallback.family = sm90a::SparseMlaFamily::rows_s16;
            fallback.domain = sm90a::SparseMlaDomain::fp16;
            fallback.codec = sm90a::SparseMlaCodec::b1;
            fallback.tp = tp;
            fallback.ctx_form = ctx_form;
            int r = 64 / sm90a::sparse_mla_heads(tp);
            if (max_rows < 320u) r = 2;
            else if (max_rows < 640u) r = std::min(r, 4);
            fallback.rows_per_cta = r;
            return fallback;
        };
        if (num_requests > 0u && max_rows <= num_requests && !ragged_verify && max_rows_per_req <= 1u) {
            auto dec_key = select_key;
            dec_key.mode = sm90a::SparseMlaMode::decode;
            auto dec_opt = sm90a::select_sparse_mla_cap_plan(dec_key);
            if (dec_opt.has_value()) plan_opt = dec_opt;
        } else if (effective_max_span > static_cast<std::uint32_t>(plan_opt->rows_per_cta) ||
                   (num_requests > 0u &&
                    max_rows > static_cast<std::uint64_t>(num_requests) *
                                   static_cast<std::uint64_t>(plan_opt->rows_per_cta))) {
            if (effective_max_span <= 5u && effective_max_span >= 2u) {
                plan_opt->rows_per_cta = static_cast<int>(effective_max_span);
                if (!sm90a::sparse_mla_supported(*plan_opt, mode, long_kv)) {
                    plan_opt = make_rows_s16_fallback();
                }
            } else {
                plan_opt = make_rows_s16_fallback();
            }
        }
    }

    auto& state = plan_cache_state();
    const PreparedPlanKey key = make_prepared_key(device, *plan_opt);
    sm90a::SparseMlaPreparedPlan prepared{};
    bool found = false;
    {
        const std::lock_guard<std::mutex> lock(state.mutex);
        auto it = state.cache.find(key);
        if (it != state.cache.end()) {
            prepared = it->second;
            found = true;
        }
    }

    if (!found) {
        if (is_capturing) {
            state.capture_misses.fetch_add(1, std::memory_order_relaxed);
            TORCH_CHECK(false,
                        "SparseMLA plan cache miss during CUDA Graph capture (device=", device,
                        ", tp=", tp, ", max_rows=", max_rows, ", max_visible=", max_visible,
                        ", family=", static_cast<int>(plan_opt->family),
                        ", splits=", plan_opt->splits,
                        "). Warm plans outside capture before capturing.");
        }
        // Pass nullptr stream: template preparation only configures kernel attributes and
        // queries occupancy, and must never bind or touch a capturing stream.
        const auto status = sm90a::prepare_sparse_mla_template(*plan_opt, max_rows, max_rows, nullptr, prepared);
        TORCH_CHECK(status == cudaSuccess, "prepare_sparse_mla_template failed: ", cudaGetErrorString(status));
        state.prepare_calls.fetch_add(1, std::memory_order_relaxed);
        const std::lock_guard<std::mutex> lock(state.mutex);
        auto [it, _] = state.cache.emplace(key, prepared);
        prepared = it->second;
    }

    prepared.workspace_bytes = sm90a::sparse_mla_workspace_bytes(*plan_opt, max_rows);
    prepared.flag_bytes = sm90a::sparse_mla_flag_bytes(*plan_opt, max_rows);
    return prepared;
}

std::tuple<std::int64_t, std::int64_t, std::int64_t> sparse_mla_plan_cache_stats_op() {
    auto& state = plan_cache_state();
    std::int64_t cached = 0;
    {
        const std::lock_guard<std::mutex> lock(state.mutex);
        cached = static_cast<std::int64_t>(state.cache.size());
    }
    return std::make_tuple(
        cached,
        state.prepare_calls.load(std::memory_order_relaxed),
        state.capture_misses.load(std::memory_order_relaxed));
}

void pack_indexer_topk_op(
    const torch::Tensor& topk_indices,
    torch::Tensor topk_positions_out,
    torch::Tensor topk_counts_out) {
    TORCH_CHECK(topk_indices.is_cuda(), "topk_indices must be a CUDA tensor");
    TORCH_CHECK(topk_positions_out.is_cuda(), "topk_positions_out must be a CUDA tensor");
    TORCH_CHECK(topk_counts_out.is_cuda(), "topk_counts_out must be a CUDA tensor");
    TORCH_CHECK(topk_indices.scalar_type() == torch::kInt32, "topk_indices must be int32");
    TORCH_CHECK(topk_positions_out.scalar_type() == torch::kInt32, "topk_positions_out must be int32");
    TORCH_CHECK(topk_counts_out.scalar_type() == torch::kInt32, "topk_counts_out must be int32");
    TORCH_CHECK(topk_indices.dim() == 2, "topk_indices must be 2D [T, K]");
    TORCH_CHECK(topk_positions_out.dim() == 2, "topk_positions_out must be 2D [T, K_out]");
    TORCH_CHECK(topk_counts_out.dim() == 1, "topk_counts_out must be 1D [T]");
    TORCH_CHECK(topk_indices.stride(1) == 1, "topk_indices must be contiguous in dim 1");
    TORCH_CHECK(topk_positions_out.stride(1) == 1, "topk_positions_out must be contiguous in dim 1");
    TORCH_CHECK(topk_counts_out.is_contiguous(), "topk_counts_out must be contiguous");

    const std::int64_t num_rows = topk_indices.size(0);
    const std::int64_t in_cols = topk_indices.size(1);
    const std::int64_t out_cols = topk_positions_out.size(1);
    TORCH_CHECK(topk_positions_out.size(0) == num_rows && topk_counts_out.size(0) == num_rows,
                "Row count mismatch in pack_indexer_topk");
    TORCH_CHECK(in_cols >= 0 && in_cols <= kTopK, "topk_indices width must be <= 512, got ", in_cols);
    TORCH_CHECK(out_cols >= in_cols && out_cols <= kTopK, "topk_positions_out width out of range: ", out_cols);

    if (num_rows == 0) return;

    const c10::cuda::CUDAGuard device_guard(topk_indices.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto status = launch_pack_indexer_topk(
        topk_indices.data_ptr<std::int32_t>(), static_cast<std::size_t>(topk_indices.stride(0)),
        topk_positions_out.data_ptr<std::int32_t>(), static_cast<std::size_t>(topk_positions_out.stride(0)),
        topk_counts_out.data_ptr<std::int32_t>(),
        static_cast<std::uint32_t>(num_rows), static_cast<std::uint32_t>(in_cols),
        static_cast<std::uint32_t>(out_cols), stream);
    TORCH_CHECK(status == cudaSuccess, "pack_indexer_topk launch failed: ", cudaGetErrorString(status));
}

std::int64_t sparse_mla_prepare_op(
    std::int64_t mode,
    std::int64_t long_kv,
    std::int64_t tp,
    std::int64_t max_rows,
    std::int64_t max_visible,
    std::int64_t ctx_form) {
    TORCH_CHECK(tp == 4 || tp == 8, "Sparse MLA supports tp=4 or tp=8, got ", tp);
    TORCH_CHECK(max_rows > 0 && max_rows <= static_cast<std::int64_t>(sm90a::kSparseMlaMaxRows),
                "max_rows out of range: ", max_rows);
    TORCH_CHECK(max_visible > 0, "max_visible must be > 0, got ", max_visible);

    int device = 0;
    const auto dev_status = cudaGetDevice(&device);
    TORCH_CHECK(dev_status == cudaSuccess, "cudaGetDevice failed: ", cudaGetErrorString(dev_status));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);

    const auto mode_e = parse_mode(mode);
    const auto long_kv_e = parse_long_kv(long_kv);
    const auto ctx_form_e = parse_ctx_form(ctx_form, false);

    const auto prepared = get_or_prepare_plan(
        device, mode_e, long_kv_e, static_cast<int>(tp),
        static_cast<std::uint32_t>(max_rows), static_cast<std::uint32_t>(max_visible),
        ctx_form_e, stream);

    // Reserve view header for max_rows + 1 so StaticGraphStepBuffers (req_cap = bucket_reqs + 1)
    // never trips workspace-too-small when use_precomputed_views == false.
    const auto header = mla_view_header_layout(static_cast<std::uint32_t>(max_rows + 1));
    std::size_t mla_ws =
        ((prepared.plan.family == sm90a::SparseMlaFamily::rows_s16 ||
          prepared.plan.family == sm90a::SparseMlaFamily::prefill_bm64) &&
         long_kv_e == sm90a::SparseMlaLongKv::none)
            ? 0u
            : prepared.workspace_bytes;
    if (mode_e == sm90a::SparseMlaMode::verify || mode_e == sm90a::SparseMlaMode::mtp) {
        // Cover all multi-row groupings (R in 2..6) so sparse_mla_forward never fails workspace checks.
        for (std::uint32_t r_req = 2u; r_req <= 6u; ++r_req) {
            const std::uint32_t probe_reqs = (static_cast<std::uint32_t>(max_rows) + r_req - 1u) / r_req;
            if (probe_reqs == 0u || static_cast<std::uint32_t>(max_rows) <= probe_reqs) continue;
            const auto p_r = get_or_prepare_plan(
                device, mode_e, long_kv_e, static_cast<int>(tp),
                static_cast<std::uint32_t>(max_rows), static_cast<std::uint32_t>(max_visible),
                ctx_form_e, stream, probe_reqs, false, r_req);
            const std::size_t ws_r =
                (p_r.plan.family == sm90a::SparseMlaFamily::rows_s16 && long_kv_e == sm90a::SparseMlaLongKv::none)
                    ? 0u
                    : p_r.workspace_bytes;
            mla_ws = std::max(mla_ws, ws_r);
        }
    }
    return static_cast<std::int64_t>(align_up_256(mla_ws) + header.total_bytes);
}

std::tuple<std::int64_t, std::int64_t> sparse_mla_workspace_info_op(
    std::int64_t mode,
    std::int64_t long_kv,
    std::int64_t tp,
    std::int64_t max_rows,
    std::int64_t max_visible,
    std::int64_t ctx_form,
    std::int64_t num_requests,
    bool ragged_verify,
    std::int64_t max_rows_per_req) {
    TORCH_CHECK(tp == 4 || tp == 8, "Sparse MLA supports tp=4 or tp=8, got ", tp);
    TORCH_CHECK(max_rows > 0 && max_rows <= static_cast<std::int64_t>(sm90a::kSparseMlaMaxRows),
                "max_rows out of range: ", max_rows);
    TORCH_CHECK(max_visible > 0, "max_visible must be > 0, got ", max_visible);
    TORCH_CHECK(num_requests >= 0 && num_requests <= static_cast<std::int64_t>(sm90a::kSparseMlaMaxRows),
                "num_requests out of range: ", num_requests);
    TORCH_CHECK(max_rows_per_req >= 0 && max_rows_per_req <= static_cast<std::int64_t>(sm90a::kSparseMlaMaxRows),
                "max_rows_per_req out of range: ", max_rows_per_req);

    int device = 0;
    const auto dev_status = cudaGetDevice(&device);
    TORCH_CHECK(dev_status == cudaSuccess, "cudaGetDevice failed: ", cudaGetErrorString(dev_status));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);

    const auto mode_e = parse_mode(mode);
    const auto long_kv_e = parse_long_kv(long_kv);
    const auto ctx_form_e = parse_ctx_form(ctx_form, false);

    const auto prepared = get_or_prepare_plan(
        device, mode_e, long_kv_e, static_cast<int>(tp),
        static_cast<std::uint32_t>(max_rows), static_cast<std::uint32_t>(max_visible),
        ctx_form_e, stream, static_cast<std::uint32_t>(num_requests), ragged_verify,
        static_cast<std::uint32_t>(max_rows_per_req));

    // StaticGraphStepBuffers passes num_requests = bucket_reqs + 1 (dummy row),
    // which can exceed max_rows by 1 and cross a 256B view-header boundary.
    const std::int64_t header_reqs = std::max<std::int64_t>(max_rows + 1, num_requests);
    const auto header = mla_view_header_layout(static_cast<std::uint32_t>(header_reqs));
    std::size_t mla_ws =
        ((prepared.plan.family == sm90a::SparseMlaFamily::rows_s16 ||
          prepared.plan.family == sm90a::SparseMlaFamily::prefill_bm64) &&
         long_kv_e == sm90a::SparseMlaLongKv::none)
            ? 0u
            : prepared.workspace_bytes;
    std::int64_t flag_stride_per_row =
        (prepared.flag_bytes > 0)
            ? static_cast<std::int64_t>(prepared.plan.head_groups) *
                  static_cast<std::int64_t>(prepared.plan.splits) *
                  static_cast<std::int64_t>(sizeof(std::uint32_t))
            : 0;
    if (num_requests == 0 && max_rows_per_req == 0 &&
        (mode_e == sm90a::SparseMlaMode::verify || mode_e == sm90a::SparseMlaMode::mtp)) {
        for (std::uint32_t r_req = 2u; r_req <= 6u; ++r_req) {
            const std::uint32_t probe_reqs = (static_cast<std::uint32_t>(max_rows) + r_req - 1u) / r_req;
            if (probe_reqs == 0u || static_cast<std::uint32_t>(max_rows) <= probe_reqs) continue;
            const auto p_r = get_or_prepare_plan(
                device, mode_e, long_kv_e, static_cast<int>(tp),
                static_cast<std::uint32_t>(max_rows), static_cast<std::uint32_t>(max_visible),
                ctx_form_e, stream, probe_reqs, false, r_req);
            const std::size_t ws_r =
                (p_r.plan.family == sm90a::SparseMlaFamily::rows_s16 && long_kv_e == sm90a::SparseMlaLongKv::none)
                    ? 0u
                    : p_r.workspace_bytes;
            mla_ws = std::max(mla_ws, ws_r);
            const std::int64_t fs_r =
                (p_r.flag_bytes > 0)
                    ? static_cast<std::int64_t>(p_r.plan.head_groups) *
                          static_cast<std::int64_t>(p_r.plan.splits) *
                          static_cast<std::int64_t>(sizeof(std::uint32_t))
                    : 0;
            flag_stride_per_row = std::max(flag_stride_per_row, fs_r);
        }
    }
    return std::make_tuple(
        static_cast<std::int64_t>(align_up_256(mla_ws) + header.total_bytes),
        flag_stride_per_row);
}

std::tuple<std::vector<std::int64_t>, std::vector<std::int64_t>> sparse_mla_breakpoints_op(
    std::int64_t mode,
    std::int64_t long_kv,
    std::int64_t tp,
    std::int64_t ctx_form,
    std::int64_t rows_per_req = 0) {
    TORCH_CHECK(tp == 4 || tp == 8, "Sparse MLA supports tp=4 or tp=8, got ", tp);
    TORCH_CHECK(rows_per_req >= 0 && rows_per_req <= 6, "rows_per_req out of range: ", rows_per_req);

    int device = 0;
    const auto dev_status = cudaGetDevice(&device);
    TORCH_CHECK(dev_status == cudaSuccess, "cudaGetDevice failed: ", cudaGetErrorString(dev_status));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        stream != nullptr && cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone;
    if (is_capturing && !sm90a::sparse_mla_cluster_capacities_cached(device)) {
        plan_cache_state().capture_misses.fetch_add(1, std::memory_order_relaxed);
        TORCH_CHECK(false,
                    "SparseMLA cluster capacities are uncached during CUDA Graph capture (device=", device,
                    "). Warm plans outside capture before querying breakpoints.");
    }

    sm90a::SparseMlaKey key{};
    key.mode = parse_mode(mode);
    key.long_kv = parse_long_kv(long_kv);
    key.tp = static_cast<int>(tp);
    key.rows = 0;  // Scan across all row counts so split-2 context breakpoints are detected.
    key.ctx_form = parse_ctx_form(ctx_form, false);
    key.rows_per_req = static_cast<std::uint32_t>(rows_per_req);

    const auto ctx_bps_u32 = sm90a::sparse_mla_context_breakpoints(key);
    std::vector<std::int64_t> ctx_bps;
    ctx_bps.reserve(ctx_bps_u32.size());
    for (auto v : ctx_bps_u32) ctx_bps.push_back(static_cast<std::int64_t>(v));

    std::vector<std::int64_t> row_bps;
    for (auto cv : ctx_bps_u32) {
        key.max_visible = cv;
        const auto rbps = sm90a::sparse_mla_row_breakpoints(key);
        for (auto rv : rbps) row_bps.push_back(static_cast<std::int64_t>(rv));
    }
    std::sort(row_bps.begin(), row_bps.end());
    row_bps.erase(std::unique(row_bps.begin(), row_bps.end()), row_bps.end());
    return std::make_tuple(std::move(row_bps), std::move(ctx_bps));
}

std::int64_t mla_batch_views_bytes_op(
    std::int64_t max_requests,
    std::int64_t num_layers,
    bool shared_curr) {
    TORCH_CHECK(max_requests >= 0 && num_layers > 0, "Invalid mla_batch_views_bytes args");
    const auto layout = mla_batch_view_layout(
        static_cast<std::uint32_t>(max_requests),
        static_cast<std::uint32_t>(num_layers),
        shared_curr);
    return static_cast<std::int64_t>(layout.total_bytes);
}

void build_mla_views_batch_op(
    const torch::Tensor& layer_ring_ptrs,
    std::int64_t cut_layer,
    const torch::Tensor& swa_hist_slot_ids,
    const torch::Tensor& swa_early_valid_begin,
    const torch::Tensor& swa_early_valid_end,
    const std::optional<torch::Tensor>& swa_late_valid_begin,
    const std::optional<torch::Tensor>& swa_late_valid_end,
    const std::optional<torch::Tensor>& swa_shared_curr_rings,
    const torch::Tensor& swa_curr_slot_ids,
    std::int64_t swa_hist_cap,
    std::int64_t swa_curr_cap,
    std::int64_t swa_hist_stride_bytes,
    std::int64_t swa_curr_stride_bytes,
    const std::optional<torch::Tensor>& page_table,
    const std::optional<torch::Tensor>& page_counts,
    const std::optional<torch::Tensor>& committed_tokens,
    torch::Tensor views_out,
    const std::optional<torch::Tensor>& page_table_slot_ids) {
    TORCH_CHECK(layer_ring_ptrs.is_cuda() && layer_ring_ptrs.scalar_type() == torch::kInt64 &&
                    layer_ring_ptrs.is_contiguous() && layer_ring_ptrs.dim() == 1,
                "layer_ring_ptrs must be contiguous CUDA int64 [num_layers]");
    const std::uint32_t num_layers = static_cast<std::uint32_t>(layer_ring_ptrs.size(0));
    const std::uint32_t num_requests = static_cast<std::uint32_t>(swa_hist_slot_ids.numel());
    if (num_layers == 0 || num_requests == 0) return;

    const bool shared_curr = swa_shared_curr_rings.has_value() && swa_shared_curr_rings->numel() > 0;
    const auto layout = mla_batch_view_layout(num_requests, num_layers, shared_curr);

    TORCH_CHECK(views_out.is_cuda() && views_out.scalar_type() == torch::kUInt8 && views_out.is_contiguous(),
                "views_out must be contiguous CUDA uint8");
    TORCH_CHECK(static_cast<std::size_t>(views_out.numel()) >= layout.total_bytes,
                "views_out too small: got ", views_out.numel(), ", need ", layout.total_bytes);
    auto* out_base = views_out.data_ptr<std::uint8_t>();
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(out_base) % 256u == 0u,
                "views_out base pointer must be 256-byte aligned");

    const c10::cuda::CUDAGuard device_guard(views_out.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    MlaBatchViewBuildParams p{};
    p.num_requests = num_requests;
    p.num_layers = num_layers;
    p.cut_layer = static_cast<std::uint32_t>(std::max<std::int64_t>(0, cut_layer));
    p.shared_curr = shared_curr;
    p.layer_ring_ptrs = reinterpret_cast<const std::uint64_t*>(layer_ring_ptrs.data_ptr<std::int64_t>());
    p.swa_hist_slot_ids = swa_hist_slot_ids.data_ptr<std::int32_t>();
    p.swa_early_valid_begin = swa_early_valid_begin.data_ptr<std::int32_t>();
    p.swa_early_valid_end = swa_early_valid_end.data_ptr<std::int32_t>();
    if (swa_late_valid_begin.has_value() && swa_late_valid_end.has_value()) {
        p.swa_late_valid_begin = swa_late_valid_begin->data_ptr<std::int32_t>();
        p.swa_late_valid_end = swa_late_valid_end->data_ptr<std::int32_t>();
    }
    p.swa_hist_cap = static_cast<std::uint32_t>(swa_hist_cap);
    p.swa_hist_stride_bytes = static_cast<std::size_t>(swa_hist_stride_bytes);
    if (shared_curr) {
        p.swa_shared_curr_rings = swa_shared_curr_rings->data_ptr<std::uint8_t>();
    }
    p.swa_curr_slot_ids = swa_curr_slot_ids.data_ptr<std::int32_t>();
    p.swa_curr_cap = static_cast<std::uint32_t>(swa_curr_cap);
    p.swa_curr_stride_bytes = static_cast<std::size_t>(swa_curr_stride_bytes);
    if (page_table.has_value() && page_table->numel() > 0) {
        p.page_table = reinterpret_cast<const std::uint32_t*>(page_table->data_ptr<std::int32_t>());
        p.page_table_stride_elems = static_cast<std::size_t>(page_table->stride(0));
        p.page_table_num_rows = static_cast<std::uint32_t>(page_table->size(0));
        if (page_table_slot_ids.has_value() && page_table_slot_ids->numel() > 0) {
            TORCH_CHECK(page_table_slot_ids->is_cuda() && page_table_slot_ids->scalar_type() == torch::kInt32 &&
                            page_table_slot_ids->is_contiguous() && page_table_slot_ids->numel() >= num_requests,
                        "page_table_slot_ids must be contiguous CUDA int32 [>=B]");
            p.page_table_slot_ids = page_table_slot_ids->data_ptr<std::int32_t>();
        }
        p.page_counts = page_counts.has_value()
                            ? reinterpret_cast<const std::uint32_t*>(page_counts->data_ptr<std::int32_t>())
                            : nullptr;
        p.committed_tokens = committed_tokens.has_value()
                                 ? reinterpret_cast<const std::uint32_t*>(committed_tokens->data_ptr<std::int32_t>())
                                 : nullptr;
    }
    p.out_base = out_base;
    p.layout = layout;

    const auto status = launch_build_mla_views_batch(p, stream);
    TORCH_CHECK(status == cudaSuccess, "build_mla_views_batch failed: ", cudaGetErrorString(status));
}

void mla_build_fp8_shadow_kv_op(
    const torch::Tensor& latent_cache,
    std::int64_t latent_page_stride_bytes,
    const torch::Tensor& page_table,
    const torch::Tensor& page_counts,
    const torch::Tensor& committed_tokens,
    const std::optional<torch::Tensor>& query_spans,
    std::int64_t tokens_per_page,
    std::int64_t compress_ratio,
    torch::Tensor shadow_kv_out,
    torch::Tensor shadow_scales_out,
    torch::Tensor req_offsets_out,
    torch::Tensor req_lens_out) {
    TORCH_CHECK(compress_ratio == 1 || compress_ratio == 2,
                "mla_build_fp8_shadow_kv compress_ratio must be 1 or 2, got ", compress_ratio);
    TORCH_CHECK(tokens_per_page > 0 && tokens_per_page % compress_ratio == 0,
                "tokens_per_page must be positive and divisible by compress_ratio");
    const std::int64_t rpp_check = tokens_per_page / compress_ratio;
    TORCH_CHECK((rpp_check & (rpp_check - 1)) == 0,
                "rows_per_page (tokens_per_page / compress_ratio = ", rpp_check, ") must be a power of two");
    TORCH_CHECK(latent_cache.is_cuda() && latent_cache.scalar_type() == torch::kUInt8 && latent_cache.is_contiguous(),
                "latent_cache must be contiguous CUDA uint8");
    TORCH_CHECK(page_table.is_cuda() && page_table.scalar_type() == torch::kInt32 &&
                    page_table.dim() == 2 && page_table.stride(1) == 1,
                "page_table must be CUDA int32 [B, max_pages] contiguous in dim 1");
    const std::uint32_t num_requests = static_cast<std::uint32_t>(page_table.size(0));
    if (num_requests == 0u) return;

    TORCH_CHECK(page_counts.is_cuda() && page_counts.scalar_type() == torch::kInt32 &&
                    page_counts.is_contiguous() && page_counts.numel() >= num_requests,
                "page_counts must be contiguous CUDA int32 [>=B]");
    TORCH_CHECK(committed_tokens.is_cuda() && committed_tokens.scalar_type() == torch::kInt32 &&
                    committed_tokens.is_contiguous() && committed_tokens.numel() >= num_requests,
                "committed_tokens must be contiguous CUDA int32 [>=B]");
    if (query_spans.has_value() && query_spans->numel() > 0) {
        TORCH_CHECK(query_spans->is_cuda() && query_spans->scalar_type() == torch::kInt32 &&
                        query_spans->is_contiguous() && query_spans->dim() == 2 &&
                        query_spans->size(0) >= num_requests && query_spans->size(1) == 3,
                    "query_spans must be contiguous CUDA int32 [>=B, 3]");
    }
    TORCH_CHECK(shadow_kv_out.is_cuda() && shadow_kv_out.is_contiguous() &&
                    (shadow_kv_out.scalar_type() == torch::kUInt8 ||
                     shadow_kv_out.scalar_type() == torch::kFloat8_e4m3fn ||
                     shadow_kv_out.scalar_type() == torch::kFloat16) &&
                    shadow_kv_out.dim() == 2,
                "shadow_kv_out must be contiguous CUDA 2D uint8/fp8/fp16");
    const std::int64_t row_bytes = shadow_kv_out.size(1) * shadow_kv_out.element_size();
    TORCH_CHECK(row_bytes == kHeadDim || row_bytes == kHeadDim * 2,
                "shadow_kv_out row size must be 512B (FP8) or 1024B (FP16), got ", row_bytes);
    const bool is_fp16 = (row_bytes == kHeadDim * 2);
    const std::uint32_t cap_rows = static_cast<std::uint32_t>(shadow_kv_out.size(0));
    TORCH_CHECK(cap_rows > 0u && (cap_rows % 64u) == 0u,
                "shadow_kv_out rows must be a positive multiple of 64, got ", cap_rows);
    if (!is_fp16) {
        TORCH_CHECK(shadow_scales_out.is_cuda() && shadow_scales_out.scalar_type() == torch::kFloat32 &&
                        shadow_scales_out.is_contiguous() && shadow_scales_out.numel() >= cap_rows,
                    "shadow_scales_out must be contiguous CUDA float32 [>=cap_rows]");
    }
    TORCH_CHECK(req_offsets_out.is_cuda() && req_offsets_out.scalar_type() == torch::kInt32 &&
                    req_offsets_out.is_contiguous() && req_offsets_out.numel() >= num_requests,
                "req_offsets_out must be contiguous CUDA int32 [>=B]");
    TORCH_CHECK(req_lens_out.is_cuda() && req_lens_out.scalar_type() == torch::kInt32 &&
                    req_lens_out.is_contiguous() && req_lens_out.numel() >= num_requests,
                "req_lens_out must be contiguous CUDA int32 [>=B]");

    const std::size_t rows_per_page = static_cast<std::size_t>(tokens_per_page / compress_ratio);
    TORCH_CHECK(static_cast<std::size_t>(latent_page_stride_bytes) >= rows_per_page * kNvfp4RowBytes,
                "latent_page_stride_bytes too small");
    const std::uint32_t latent_num_pages = static_cast<std::uint32_t>(
        static_cast<std::size_t>(latent_cache.numel()) / static_cast<std::size_t>(latent_page_stride_bytes));

    const c10::cuda::CUDAGuard device_guard(latent_cache.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    sm90a::BuildShadowKvParams p{};
    p.latent_base = latent_cache.data_ptr<std::uint8_t>();
    p.latent_page_stride_bytes = static_cast<std::size_t>(latent_page_stride_bytes);
    p.latent_scale_offset_bytes = rows_per_page * static_cast<std::size_t>(kNvfp4DataBytes);
    p.latent_num_pages = latent_num_pages;
    p.page_table = reinterpret_cast<const std::uint32_t*>(page_table.data_ptr<std::int32_t>());
    p.page_table_stride_elems = static_cast<std::size_t>(page_table.stride(0));
    p.page_counts = reinterpret_cast<const std::uint32_t*>(page_counts.data_ptr<std::int32_t>());
    p.query_spans = (query_spans.has_value() && query_spans->numel() > 0)
                        ? reinterpret_cast<const deepseek_v41::context::QuerySpan*>(query_spans->data_ptr<std::int32_t>())
                        : nullptr;
    p.committed_tokens = reinterpret_cast<const std::uint32_t*>(committed_tokens.data_ptr<std::int32_t>());
    p.num_requests = num_requests;
    p.tokens_per_page = static_cast<std::uint32_t>(tokens_per_page);
    p.compress_ratio = static_cast<std::uint32_t>(compress_ratio);
    p.shadow_kv = static_cast<std::uint8_t*>(shadow_kv_out.data_ptr());
    p.shadow_scales = is_fp16 ? nullptr : shadow_scales_out.data_ptr<float>();
    p.req_offsets = reinterpret_cast<std::uint32_t*>(req_offsets_out.data_ptr<std::int32_t>());
    p.req_lens = reinterpret_cast<std::uint32_t*>(req_lens_out.data_ptr<std::int32_t>());
    p.cap_rows = cap_rows;
    p.is_fp16 = is_fp16;

    const auto status = sm90a::launch_build_fp8_shadow_kv(p, stream);
    TORCH_CHECK(status == cudaSuccess, "mla_build_fp8_shadow_kv failed: ", cudaGetErrorString(status));
}

void mla_gather_topk_union_shadow_kv_op(
    const torch::Tensor& latent_cache,
    std::int64_t latent_page_stride_bytes,
    const torch::Tensor& page_table,
    const torch::Tensor& page_counts,
    const std::optional<torch::Tensor>& committed_tokens,
    const torch::Tensor& query_spans,
    const torch::Tensor& topk_positions,
    const torch::Tensor& topk_counts,
    std::int64_t tokens_per_page,
    std::int64_t compress_ratio,
    std::int64_t max_u,
    torch::Tensor shadow_kv_out,
    torch::Tensor union_counts_out,
    torch::Tensor union_masks_out,
    const std::optional<torch::Tensor>& page_table_slot_ids,
    const std::optional<torch::Tensor>& device_rows,
    const std::optional<torch::Tensor>& device_requests,
    std::int64_t cap_rows) {
    TORCH_CHECK(compress_ratio == 1 || compress_ratio == 2,
                "mla_gather_topk_union_shadow_kv compress_ratio must be 1 or 2, got ", compress_ratio);
    TORCH_CHECK(tokens_per_page > 0 && tokens_per_page % compress_ratio == 0,
                "tokens_per_page must be positive and divisible by compress_ratio");
    const std::int64_t rpp_check = tokens_per_page / compress_ratio;
    TORCH_CHECK((rpp_check & (rpp_check - 1)) == 0,
                "rows_per_page (tokens_per_page / compress_ratio = ", rpp_check, ") must be a power of two");
    TORCH_CHECK(max_u > 0 && (max_u % 64) == 0, "max_u must be positive multiple of 64, got ", max_u);
    TORCH_CHECK(latent_cache.is_cuda() && latent_cache.scalar_type() == torch::kUInt8 && latent_cache.is_contiguous(),
                "latent_cache must be contiguous CUDA uint8");
    TORCH_CHECK(page_table.is_cuda() && page_table.scalar_type() == torch::kInt32 &&
                    page_table.dim() == 2 && page_table.stride(1) == 1,
                "page_table must be CUDA int32 [num_rows, max_pages] contiguous in dim 1");
    TORCH_CHECK(query_spans.is_cuda() && query_spans.scalar_type() == torch::kInt32 &&
                    query_spans.is_contiguous() && query_spans.dim() == 2 && query_spans.size(1) == 3,
                "query_spans must be contiguous CUDA int32 [B, 3]");
    const std::uint32_t num_requests = static_cast<std::uint32_t>(query_spans.size(0));
    if (num_requests == 0u) return;

    TORCH_CHECK(page_counts.is_cuda() && page_counts.scalar_type() == torch::kInt32 &&
                    page_counts.is_contiguous() && page_counts.numel() >= num_requests,
                "page_counts must be contiguous CUDA int32 [>=B]");
    if (page_table_slot_ids.has_value() && page_table_slot_ids->numel() > 0) {
        TORCH_CHECK(page_table_slot_ids->is_cuda() && page_table_slot_ids->scalar_type() == torch::kInt32 &&
                        page_table_slot_ids->is_contiguous() && page_table_slot_ids->numel() >= num_requests,
                    "page_table_slot_ids must be contiguous CUDA int32 [>=B]");
    } else {
        TORCH_CHECK(page_table.size(0) >= num_requests, "page_table rows < B");
    }
    TORCH_CHECK(topk_positions.is_cuda() && topk_positions.scalar_type() == torch::kInt32 &&
                    topk_positions.dim() == 2 && topk_positions.stride(1) == 1 &&
                    topk_positions.size(1) == kTopK,
                "topk_positions must be CUDA int32 [>=T, 512] contiguous in dim 1");
    TORCH_CHECK(topk_counts.is_cuda() && topk_counts.scalar_type() == torch::kInt32 &&
                    topk_counts.is_contiguous(),
                "topk_counts must be contiguous CUDA int32 [>=T]");

    TORCH_CHECK(shadow_kv_out.is_cuda() && shadow_kv_out.is_contiguous() && shadow_kv_out.dim() == 2 &&
                    (shadow_kv_out.scalar_type() == torch::kFloat16 ||
                     shadow_kv_out.scalar_type() == torch::kUInt8),
                "shadow_kv_out must be contiguous CUDA 2D fp16 or uint8");
    const std::int64_t row_bytes = shadow_kv_out.size(1) * shadow_kv_out.element_size();
    TORCH_CHECK(row_bytes == kHeadDim * 2, "shadow_kv_out row size must be 1024B (FP16), got ", row_bytes);
    const std::int64_t need_rows = static_cast<std::int64_t>(num_requests) * max_u;
    TORCH_CHECK(shadow_kv_out.size(0) >= need_rows, "shadow_kv_out rows too small: ", shadow_kv_out.size(0), " < ", need_rows);
    TORCH_CHECK(union_counts_out.is_cuda() && union_counts_out.scalar_type() == torch::kInt32 &&
                    union_counts_out.is_contiguous() && union_counts_out.numel() >= num_requests,
                "union_counts_out must be contiguous CUDA int32 [>=B]");
    TORCH_CHECK(union_masks_out.is_cuda() && union_masks_out.scalar_type() == torch::kUInt8 &&
                    union_masks_out.is_contiguous() && union_masks_out.numel() >= need_rows,
                "union_masks_out must be contiguous CUDA uint8 [>=B*max_u]");

    const std::size_t rows_per_page = static_cast<std::size_t>(tokens_per_page / compress_ratio);
    TORCH_CHECK(static_cast<std::size_t>(latent_page_stride_bytes) >= rows_per_page * kNvfp4RowBytes,
                "latent_page_stride_bytes too small");
    const std::uint32_t latent_num_pages = static_cast<std::uint32_t>(
        static_cast<std::size_t>(latent_cache.numel()) / static_cast<std::size_t>(latent_page_stride_bytes));

    const c10::cuda::CUDAGuard device_guard(latent_cache.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    sm90a::GatherDecodeShadowParams p{};
    p.latent_base = latent_cache.data_ptr<std::uint8_t>();
    p.latent_page_stride_bytes = static_cast<std::size_t>(latent_page_stride_bytes);
    p.latent_scale_offset_bytes = rows_per_page * static_cast<std::size_t>(kNvfp4DataBytes);
    p.latent_num_pages = latent_num_pages;
    p.page_table = reinterpret_cast<const std::uint32_t*>(page_table.data_ptr<std::int32_t>());
    p.page_table_stride_elems = static_cast<std::size_t>(page_table.stride(0));
    p.page_table_num_rows = static_cast<std::uint32_t>(page_table.size(0));
    if (page_table_slot_ids.has_value() && page_table_slot_ids->numel() > 0) {
        p.page_table_slot_ids = page_table_slot_ids->data_ptr<std::int32_t>();
    }
    p.page_counts = reinterpret_cast<const std::uint32_t*>(page_counts.data_ptr<std::int32_t>());
    if (committed_tokens.has_value() && committed_tokens->numel() > 0) {
        p.committed_tokens = reinterpret_cast<const std::uint32_t*>(committed_tokens->data_ptr<std::int32_t>());
    }
    p.query_spans = reinterpret_cast<const deepseek_v41::context::QuerySpan*>(query_spans.data_ptr<std::int32_t>());
    p.topk_positions = reinterpret_cast<const std::uint32_t*>(topk_positions.data_ptr<std::int32_t>());
    p.topk_pos_stride = static_cast<std::size_t>(topk_positions.stride(0));
    p.topk_counts = reinterpret_cast<const std::uint32_t*>(topk_counts.data_ptr<std::int32_t>());
    if (device_rows.has_value() && device_rows->numel() > 0) {
        TORCH_CHECK(device_rows->is_cuda() && device_rows->scalar_type() == torch::kInt32 && device_rows->is_contiguous());
        p.device_rows = reinterpret_cast<const std::uint32_t*>(device_rows->data_ptr<std::int32_t>());
    }
    if (device_requests.has_value() && device_requests->numel() > 0) {
        TORCH_CHECK(device_requests->is_cuda() && device_requests->scalar_type() == torch::kInt32 && device_requests->is_contiguous());
        p.device_requests = reinterpret_cast<const std::uint32_t*>(device_requests->data_ptr<std::int32_t>());
    }
    p.cap_rows = cap_rows > 0 ? static_cast<std::uint32_t>(cap_rows) : static_cast<std::uint32_t>(topk_positions.size(0));
    p.num_requests = num_requests;
    p.tokens_per_page = static_cast<std::uint32_t>(tokens_per_page);
    p.compress_ratio = static_cast<std::uint32_t>(compress_ratio);
    p.shadow_kv = static_cast<std::uint8_t*>(shadow_kv_out.data_ptr());
    p.union_counts = union_counts_out.data_ptr<std::int32_t>();
    p.union_masks = union_masks_out.data_ptr<std::uint8_t>();
    p.max_u = static_cast<std::uint32_t>(max_u);

    const auto status = sm90a::launch_gather_topk_union_nvfp4_to_fp16(p, stream);
    TORCH_CHECK(status == cudaSuccess, "mla_gather_topk_union_shadow_kv failed: ", cudaGetErrorString(status));
}

std::int64_t mla_decode_shadow_split_workspace_bytes_op(
    std::int64_t tp,
    std::int64_t max_rows,
    std::int64_t splits) {
    TORCH_CHECK(tp == 4 || tp == 8, "tp must be 4 or 8");
    TORCH_CHECK(max_rows >= 0 && splits >= 1 && splits <= 16, "invalid decode shadow split args");
    return static_cast<std::int64_t>(sm90a::decode_mla_shadow_split_workspace_bytes(
        static_cast<int>(tp), static_cast<std::uint32_t>(max_rows), static_cast<std::int32_t>(splits)));
}

void sparse_mla_forward_op(
    std::int64_t mode,
    std::int64_t long_kv,
    std::int64_t tp,
    std::int64_t ctx_form,
    std::int64_t max_rows,
    std::int64_t max_visible,
    const torch::Tensor& q,
    const torch::Tensor& sink,
    const torch::Tensor& rope,
    const torch::Tensor& query_spans,
    const torch::Tensor& row_requests,
    const torch::Tensor& swa_hist_rings,
    const torch::Tensor& swa_hist_slot_ids,
    const torch::Tensor& swa_hist_valid_begin,
    const torch::Tensor& swa_hist_valid_end,
    const torch::Tensor& swa_curr_rings,
    const torch::Tensor& swa_curr_slot_ids,
    std::int64_t swa_hist_cap,
    std::int64_t swa_curr_cap,
    std::int64_t swa_hist_stride_bytes,
    std::int64_t swa_curr_stride_bytes,
    const std::optional<torch::Tensor>& page_table,
    const std::optional<torch::Tensor>& page_counts,
    const std::optional<torch::Tensor>& committed_tokens,
    std::int64_t tokens_per_page,
    const std::optional<torch::Tensor>& latent_cache,
    std::int64_t latent_page_stride_bytes,
    const std::optional<torch::Tensor>& topk_positions,
    const std::optional<torch::Tensor>& topk_counts,
    const std::optional<torch::Tensor>& query_tiles,
    const std::optional<torch::Tensor>& device_rows,
    const std::optional<torch::Tensor>& device_requests,
    torch::Tensor workspace,
    torch::Tensor out_bf16,
    const std::optional<torch::Tensor>& out_fp8,
    const std::optional<torch::Tensor>& out_fp8_scales,
    const std::optional<torch::Tensor>& precomputed_views,
    std::int64_t view_layer_index,
    std::int64_t view_num_layers,
    bool view_shared_curr,
    const std::optional<torch::Tensor>& shadow_kv,
    const std::optional<torch::Tensor>& shadow_scales,
    const std::optional<torch::Tensor>& shadow_req_offsets,
    const std::optional<torch::Tensor>& shadow_req_lens,
    bool dense_causal_long,
    const std::optional<torch::Tensor>& page_table_slot_ids,
    const std::optional<torch::Tensor>& decode_shadow_kv,
    const std::optional<torch::Tensor>& decode_shadow_counts,
    const std::optional<torch::Tensor>& decode_shadow_masks,
    const std::optional<torch::Tensor>& decode_shadow_split_ws,
    std::int64_t decode_shadow_splits,
    bool ragged_verify,
    std::int64_t decode_shadow_head_groups,
    std::int64_t decode_shadow_max_r,
    std::int64_t max_rows_per_req) {
    TORCH_CHECK(tp == 4 || tp == 8, "Sparse MLA supports tp=4 or tp=8, got ", tp);
    TORCH_CHECK(max_rows > 0 && max_rows <= static_cast<std::int64_t>(sm90a::kSparseMlaMaxRows),
                "max_rows out of range: ", max_rows);
    TORCH_CHECK(max_visible > 0, "max_visible must be > 0");
    TORCH_CHECK(max_rows_per_req >= 0 && max_rows_per_req <= static_cast<std::int64_t>(sm90a::kSparseMlaMaxRows),
                "max_rows_per_req out of range: ", max_rows_per_req);

    const c10::cuda::CUDAGuard device_guard(q.device());
    const int device = q.device().index();
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);

    const auto mode_e = parse_mode(mode);
    const auto long_kv_e = parse_long_kv(long_kv);
    const bool has_fp8 = out_fp8.has_value() && out_fp8->numel() > 0;
    const auto ctx_form_e = parse_ctx_form(ctx_form, has_fp8);
    const int heads = sm90a::sparse_mla_heads(static_cast<int>(tp));
    const std::int64_t row_width = static_cast<std::int64_t>(heads) * kHeadDim;

    // Validate Q: bf16 [T, H, 512] or [T, H * 512].
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16, "q must be CUDA bfloat16");
    std::int64_t q_rows = 0;
    std::size_t q_row_stride = 0;
    if (q.dim() == 3) {
        TORCH_CHECK(q.size(1) == heads && q.size(2) == kHeadDim,
                    "q shape must be [T, ", heads, ", 512]");
        TORCH_CHECK(q.stride(2) == 1 && q.stride(1) == kHeadDim,
                    "q must be contiguous in (H, 512)");
        q_rows = q.size(0);
        q_row_stride = static_cast<std::size_t>(q.stride(0));
    } else if (q.dim() == 2) {
        TORCH_CHECK(q.size(1) == row_width && q.stride(1) == 1,
                    "q 2D shape must be [T, ", row_width, "] contiguous in dim 1");
        q_rows = q.size(0);
        q_row_stride = static_cast<std::size_t>(q.stride(0));
    } else {
        TORCH_CHECK(false, "q must be 2D or 3D, got dim=", q.dim());
    }

    const bool has_device_rows = device_rows.has_value();
    if (!has_device_rows && q_rows == 0) return;
    TORCH_CHECK(q_rows <= max_rows, "q rows (", q_rows, ") exceeds max_rows (", max_rows, ")");
    TORCH_CHECK(!has_device_rows || q_rows == max_rows,
                "Dynamic SparseMLA requires capacity-sized Q storage (q_rows=", q_rows,
                ", max_rows=", max_rows, ")");
    const std::uint32_t cap = static_cast<std::uint32_t>(max_rows);

    // Validate sink, rope, query_spans, row_requests.
    TORCH_CHECK(sink.is_cuda() && sink.scalar_type() == torch::kFloat32 && sink.is_contiguous() &&
                    sink.numel() == heads,
                "sink must be contiguous CUDA float32 [", heads, "]");
    TORCH_CHECK(rope.is_cuda() && rope.scalar_type() == torch::kFloat32 && rope.dim() == 2 &&
                    rope.size(1) == kRopeDim && rope.stride(1) == 1,
                "rope must be CUDA float32 [max_pos, 64] contiguous in dim 1");
    TORCH_CHECK(query_spans.is_cuda() && query_spans.scalar_type() == torch::kInt32 &&
                    query_spans.is_contiguous() && query_spans.dim() == 2 && query_spans.size(1) == 3,
                "query_spans must be contiguous CUDA int32 [B_cap, 3]");
    const std::uint32_t num_requests = static_cast<std::uint32_t>(query_spans.size(0));
    TORCH_CHECK(num_requests > 0 && num_requests <= sm90a::kSparseMlaMaxRows,
                "query_spans count out of range: ", num_requests);

    const std::uint32_t* row_requests_ptr = nullptr;
    if (row_requests.numel() > 0) {
        TORCH_CHECK(row_requests.is_cuda() && row_requests.scalar_type() == torch::kInt32 &&
                        row_requests.is_contiguous() && row_requests.dim() == 1 &&
                        row_requests.size(0) >= q_rows,
                    "row_requests must be contiguous CUDA int32 [>= T]");
        row_requests_ptr = reinterpret_cast<const std::uint32_t*>(row_requests.data_ptr<std::int32_t>());
    }

    // Validate SWA tensors.
    TORCH_CHECK(swa_hist_rings.is_cuda() && swa_hist_rings.scalar_type() == torch::kUInt8 &&
                    swa_hist_rings.is_contiguous(),
                "swa_hist_rings must be contiguous CUDA uint8");
    TORCH_CHECK(swa_curr_rings.is_cuda() && swa_curr_rings.scalar_type() == torch::kUInt8 &&
                    swa_curr_rings.is_contiguous(),
                "swa_curr_rings must be contiguous CUDA uint8");
    TORCH_CHECK(swa_hist_slot_ids.is_cuda() && swa_hist_slot_ids.scalar_type() == torch::kInt32 &&
                    swa_hist_slot_ids.is_contiguous() && swa_hist_slot_ids.numel() == num_requests,
                "swa_hist_slot_ids must be contiguous CUDA int32 [B_cap]");
    TORCH_CHECK(swa_hist_valid_begin.is_cuda() && swa_hist_valid_begin.scalar_type() == torch::kInt32 &&
                    swa_hist_valid_begin.is_contiguous() && swa_hist_valid_begin.numel() == num_requests,
                "swa_hist_valid_begin must be contiguous CUDA int32 [B_cap]");
    TORCH_CHECK(swa_hist_valid_end.is_cuda() && swa_hist_valid_end.scalar_type() == torch::kInt32 &&
                    swa_hist_valid_end.is_contiguous() && swa_hist_valid_end.numel() == num_requests,
                "swa_hist_valid_end must be contiguous CUDA int32 [B_cap]");
    TORCH_CHECK(swa_curr_slot_ids.is_cuda() && swa_curr_slot_ids.scalar_type() == torch::kInt32 &&
                    swa_curr_slot_ids.is_contiguous() && swa_curr_slot_ids.numel() == num_requests,
                "swa_curr_slot_ids must be contiguous CUDA int32 [B_cap]");
    TORCH_CHECK(swa_hist_cap >= kSlidingWindow && swa_curr_cap >= kSlidingWindow,
                "SWA ring capacities must be >= 128");
    TORCH_CHECK(swa_hist_stride_bytes >= swa_hist_cap * kSwaRowBytes &&
                    swa_curr_stride_bytes >= swa_curr_cap * kSwaRowBytes,
                "SWA ring byte strides too small");

    // Prepare or retrieve cached plan.
    const auto prepared = get_or_prepare_plan(
        device, mode_e, long_kv_e, static_cast<int>(tp), cap,
        static_cast<std::uint32_t>(max_visible), ctx_form_e, stream, num_requests, ragged_verify,
        static_cast<std::uint32_t>(max_rows_per_req));

    // Validate workspace capacity & alignment.
    // Place mla_ws at offset 0 so arrival flags stay pinned at fixed offset 0
    // across varying num_requests, and place per-call view headers right after.
    TORCH_CHECK(workspace.is_cuda() && workspace.scalar_type() == torch::kUInt8 && workspace.is_contiguous(),
                "workspace must be contiguous CUDA uint8");
    const bool use_precomputed_views =
        precomputed_views.has_value() && precomputed_views->numel() > 0 && view_num_layers > 0;
    const auto header = mla_view_header_layout(num_requests);
    const std::size_t mla_ws_bytes =
        ((prepared.plan.family == sm90a::SparseMlaFamily::rows_s16 ||
          prepared.plan.family == sm90a::SparseMlaFamily::prefill_bm64) &&
         long_kv_e == sm90a::SparseMlaLongKv::none)
            ? 0u
            : prepared.workspace_bytes;
    const std::size_t mla_ws_aligned = align_up_256(mla_ws_bytes);
    const std::size_t required_ws = use_precomputed_views ? mla_ws_aligned : (mla_ws_aligned + header.total_bytes);
    TORCH_CHECK(static_cast<std::size_t>(workspace.numel()) >= required_ws,
                "workspace too small: got ", workspace.numel(), " bytes, need ", required_ws);
    auto* ws_base = workspace.data_ptr<std::uint8_t>();
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(ws_base) % 256u == 0u,
                "workspace base pointer must be 256-byte aligned");

    std::uint8_t* mla_ws = ws_base;
    deepseek_v41::context::SwaReadView* swa_read_views = nullptr;
    deepseek_v41::context::SwaWriteView* swa_write_views = nullptr;
    deepseek_v41::context::RequestPrefixView* prefix_views = nullptr;
    if (use_precomputed_views) {
        TORCH_CHECK(precomputed_views->is_cuda() && precomputed_views->scalar_type() == torch::kUInt8 &&
                        precomputed_views->is_contiguous(),
                    "precomputed_views must be contiguous CUDA uint8");
        TORCH_CHECK(view_layer_index >= 0 && view_layer_index < view_num_layers,
                    "view_layer_index out of range: ", view_layer_index, " / ", view_num_layers);
        const auto batch_layout = mla_batch_view_layout(
            num_requests, static_cast<std::uint32_t>(view_num_layers), view_shared_curr);
        TORCH_CHECK(static_cast<std::size_t>(precomputed_views->numel()) >= batch_layout.total_bytes,
                    "precomputed_views too small");
        auto* pv_base = precomputed_views->data_ptr<std::uint8_t>();
        const std::size_t w_idx = view_shared_curr ? 0u : static_cast<std::size_t>(view_layer_index);
        swa_read_views = reinterpret_cast<deepseek_v41::context::SwaReadView*>(
            pv_base + batch_layout.swa_read_offset +
            static_cast<std::size_t>(view_layer_index) * batch_layout.swa_read_layer_stride);
        swa_write_views = reinterpret_cast<deepseek_v41::context::SwaWriteView*>(
            pv_base + batch_layout.swa_write_offset + w_idx * batch_layout.swa_write_layer_stride);
        prefix_views = reinterpret_cast<deepseek_v41::context::RequestPrefixView*>(pv_base + batch_layout.prefix_offset);
    } else {
        std::uint8_t* header_base = ws_base + mla_ws_aligned;
        swa_read_views = reinterpret_cast<deepseek_v41::context::SwaReadView*>(header_base + header.swa_read_offset);
        swa_write_views = reinterpret_cast<deepseek_v41::context::SwaWriteView*>(header_base + header.swa_write_offset);
        prefix_views = reinterpret_cast<deepseek_v41::context::RequestPrefixView*>(header_base + header.prefix_offset);
    }

    // Build SparseMlaInputs.
    sm90a::SparseMlaInputs in{};
    in.mode = mode_e;
    in.row_count = has_device_rows ? cap : static_cast<std::uint32_t>(q_rows);
    in.request_count = num_requests;
    in.query_spans = reinterpret_cast<const deepseek_v41::context::QuerySpan*>(query_spans.data_ptr<std::int32_t>());
    in.row_requests = row_requests_ptr;
    in.q = {reinterpret_cast<const deepseek_v41::context::Bf16Bits*>(q.data_ptr<at::BFloat16>()), q_row_stride};
    in.sink = sink.data_ptr<float>();
    in.swa_history = swa_read_views;
    in.swa_current = swa_write_views;
    in.long_kv = long_kv_e;
    in.rope = {rope.data_ptr<float>(), static_cast<std::size_t>(rope.stride(0))};

    if (query_tiles.has_value() && query_tiles->numel() > 0) {
        TORCH_CHECK(query_tiles->is_cuda() && query_tiles->scalar_type() == torch::kInt32 &&
                        query_tiles->is_contiguous() && query_tiles->dim() == 2 && query_tiles->size(1) == 3,
                    "query_tiles must be contiguous CUDA int32 [num_tiles, 3]");
        in.query_tiles = reinterpret_cast<const deepseek_v41::context::QueryTile*>(query_tiles->data_ptr<std::int32_t>());
        in.query_tile_count = static_cast<std::uint32_t>(query_tiles->size(0));
    }

    if (has_device_rows) {
        TORCH_CHECK(device_rows->is_cuda() && device_rows->scalar_type() == torch::kInt32 &&
                        device_rows->is_contiguous() && device_rows->numel() >= 1,
                    "device_rows must be contiguous CUDA int32 [>=1]");
        in.device_rows = reinterpret_cast<const std::uint32_t*>(device_rows->data_ptr<std::int32_t>());
    }
    if (device_requests.has_value()) {
        TORCH_CHECK(device_requests->is_cuda() && device_requests->scalar_type() == torch::kInt32 &&
                        device_requests->is_contiguous() && device_requests->numel() >= 1,
                    "device_requests must be contiguous CUDA int32 [>=1]");
        in.device_requests = reinterpret_cast<const std::uint32_t*>(device_requests->data_ptr<std::int32_t>());
    }

    // Populate view-builder parameters.
    MlaViewBuildParams view_params{};
    view_params.num_requests = num_requests;
    view_params.swa_hist_rings = swa_hist_rings.data_ptr<std::uint8_t>();
    view_params.swa_hist_slot_ids = swa_hist_slot_ids.data_ptr<std::int32_t>();
    view_params.swa_hist_valid_begin = swa_hist_valid_begin.data_ptr<std::int32_t>();
    view_params.swa_hist_valid_end = swa_hist_valid_end.data_ptr<std::int32_t>();
    view_params.swa_hist_cap = static_cast<std::uint32_t>(swa_hist_cap);
    view_params.swa_hist_stride_bytes = static_cast<std::size_t>(swa_hist_stride_bytes);
    view_params.swa_curr_rings = swa_curr_rings.data_ptr<std::uint8_t>();
    view_params.swa_curr_slot_ids = swa_curr_slot_ids.data_ptr<std::int32_t>();
    view_params.swa_curr_cap = static_cast<std::uint32_t>(swa_curr_cap);
    view_params.swa_curr_stride_bytes = static_cast<std::size_t>(swa_curr_stride_bytes);
    view_params.swa_read_out = swa_read_views;
    view_params.swa_write_out = swa_write_views;
    view_params.prefix_out = prefix_views;

    // Long-range KV validation and binding.
    if (long_kv_e != sm90a::SparseMlaLongKv::none) {
        TORCH_CHECK(page_table.has_value() && page_counts.has_value() && committed_tokens.has_value() &&
                        latent_cache.has_value() && topk_positions.has_value() && topk_counts.has_value(),
                    "Long-range Sparse MLA requires page_table, page_counts, committed_tokens, "
                    "latent_cache, topk_positions, topk_counts");
        const bool has_pt_slot_ids = page_table_slot_ids.has_value() && page_table_slot_ids->numel() > 0;
        if (has_pt_slot_ids) {
            TORCH_CHECK(page_table_slot_ids->is_cuda() && page_table_slot_ids->scalar_type() == torch::kInt32 &&
                            page_table_slot_ids->is_contiguous() && page_table_slot_ids->numel() >= num_requests,
                        "page_table_slot_ids must be contiguous CUDA int32 [>=B_cap]");
        }
        TORCH_CHECK(page_table->is_cuda() && page_table->scalar_type() == torch::kInt32 &&
                        page_table->dim() == 2 &&
                        (has_pt_slot_ids ? (page_table->size(0) > 0) : (page_table->size(0) == num_requests)) &&
                        page_table->stride(1) == 1,
                    "page_table must be CUDA int32 [B_cap or max_seqs, max_pages] contiguous in dim 1");
        TORCH_CHECK(page_counts->is_cuda() && page_counts->scalar_type() == torch::kInt32 &&
                        page_counts->is_contiguous() && page_counts->numel() == num_requests,
                    "page_counts must be contiguous CUDA int32 [B_cap]");
        TORCH_CHECK(committed_tokens->is_cuda() && committed_tokens->scalar_type() == torch::kInt32 &&
                        committed_tokens->is_contiguous() && committed_tokens->numel() == num_requests,
                    "committed_tokens must be contiguous CUDA int32 [B_cap]");
        TORCH_CHECK(latent_cache->is_cuda() && latent_cache->scalar_type() == torch::kUInt8 &&
                        latent_cache->is_contiguous(),
                    "latent_cache must be contiguous CUDA uint8");
        TORCH_CHECK(topk_positions->is_cuda() && topk_positions->scalar_type() == torch::kInt32 &&
                        topk_positions->dim() == 2 && topk_positions->size(0) >= q_rows &&
                        topk_positions->size(1) >= static_cast<std::int64_t>(sm90a::kSparseMlaTopK) &&
                        topk_positions->stride(1) == 1,
                    "topk_positions must be CUDA int32 [>=T, >=512] contiguous in dim 1");
        TORCH_CHECK(topk_counts->is_cuda() && topk_counts->scalar_type() == torch::kInt32 &&
                        topk_counts->is_contiguous() && topk_counts->dim() == 1 && topk_counts->size(0) >= q_rows,
                    "topk_counts must be contiguous CUDA int32 [>=T]");

        const std::int64_t ratio = (long_kv_e == sm90a::SparseMlaLongKv::c2) ? 2 : 1;
        TORCH_CHECK(tokens_per_page > 0 && tokens_per_page % ratio == 0,
                    "tokens_per_page must be positive and divisible by compression ratio");
        const std::size_t rows_per_page = static_cast<std::size_t>(tokens_per_page / ratio);
        TORCH_CHECK((rows_per_page & (rows_per_page - 1u)) == 0u,
                    "rows_per_page (tokens_per_page / compression_ratio = ", rows_per_page,
                    ") must be a power of two");
        TORCH_CHECK(static_cast<std::size_t>(latent_page_stride_bytes) >= rows_per_page * kNvfp4RowBytes,
                    "latent_page_stride_bytes too small");
        const std::uint32_t latent_num_pages = static_cast<std::uint32_t>(
            static_cast<std::size_t>(latent_cache->numel()) / static_cast<std::size_t>(latent_page_stride_bytes));

        view_params.page_table = reinterpret_cast<const std::uint32_t*>(page_table->data_ptr<std::int32_t>());
        view_params.page_table_stride_elems = static_cast<std::size_t>(page_table->stride(0));
        view_params.page_table_num_rows = static_cast<std::uint32_t>(page_table->size(0));
        view_params.page_table_slot_ids = has_pt_slot_ids ? page_table_slot_ids->data_ptr<std::int32_t>() : nullptr;
        view_params.page_counts = reinterpret_cast<const std::uint32_t*>(page_counts->data_ptr<std::int32_t>());
        view_params.committed_tokens =
            reinterpret_cast<const std::uint32_t*>(committed_tokens->data_ptr<std::int32_t>());

        in.pages = {prefix_views, static_cast<std::uint32_t>(tokens_per_page)};
        in.latent = {
            latent_cache->data_ptr<std::uint8_t>(),
            static_cast<std::size_t>(latent_page_stride_bytes),
            rows_per_page * static_cast<std::size_t>(kNvfp4DataBytes),
            latent_num_pages,
        };
        in.topk_positions = {
            reinterpret_cast<const std::uint32_t*>(topk_positions->data_ptr<std::int32_t>()),
            static_cast<std::size_t>(topk_positions->stride(0)),
        };
        in.topk_counts = reinterpret_cast<const std::uint32_t*>(topk_counts->data_ptr<std::int32_t>());
    }

    // Build SparseMlaOutputs.
    const bool is_blk128_only = (ctx_form == kCtxFormFp8Blk128);
    const bool is_blk128_both = (ctx_form == kCtxFormBf16AndFp8Blk128);
    const bool is_blk128 = (is_blk128_only || is_blk128_both);
    sm90a::SparseMlaOutputs out{};
    out.bf16_raw = (ctx_form_e == sm90a::SparseMlaCtxForm::bf16_raw);
    out.fp8_blk128 = is_blk128;

    if (ctx_form_e != sm90a::SparseMlaCtxForm::fp8 && !is_blk128_only) {
        TORCH_CHECK(out_bf16.is_cuda() && out_bf16.device() == q.device() &&
                        out_bf16.scalar_type() == torch::kBFloat16,
                    "out_bf16 must be CUDA bfloat16 on same device as q");
        std::size_t out_stride = 0;
        if (out_bf16.dim() == 3) {
            TORCH_CHECK(out_bf16.size(0) >= q_rows && out_bf16.size(1) == heads && out_bf16.size(2) == kHeadDim &&
                            out_bf16.stride(2) == 1 && out_bf16.stride(1) == kHeadDim,
                        "out_bf16 3D shape must be [>=T, ", heads, ", 512] contiguous in (H, 512)");
            out_stride = static_cast<std::size_t>(out_bf16.stride(0));
        } else if (out_bf16.dim() == 2) {
            TORCH_CHECK(out_bf16.size(0) >= q_rows && out_bf16.size(1) == row_width && out_bf16.stride(1) == 1,
                        "out_bf16 2D shape must be [>=T, ", row_width, "] contiguous in dim 1");
            out_stride = static_cast<std::size_t>(out_bf16.stride(0));
        } else {
            TORCH_CHECK(false, "out_bf16 must be 2D or 3D");
        }
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(out_bf16.data_ptr()) % 16) == 0 && (out_stride % 8) == 0,
                    "out_bf16 pointer and row stride must be 16-byte aligned for vectorized stores");
        out.ctx_bf16 = {
            reinterpret_cast<deepseek_v41::context::Bf16Bits*>(out_bf16.data_ptr<at::BFloat16>()),
            out_stride,
        };
    }

    at::Tensor wo_fp8_owner, wo_sc_owner;
    std::uint8_t* wo_fp8_ptr = nullptr;
    std::uint32_t* wo_sc_ptr = nullptr;
    int wo_t_aligned = 0;
    bool publish_wo_handoff = false;

    if (is_blk128) {
        if (out_fp8.has_value() && out_fp8->numel() > 0) {
            TORCH_CHECK(out_fp8_scales.has_value() && out_fp8_scales->numel() > 0,
                        "out_fp8_scales is required when out_fp8 is provided in K128 mode");
            TORCH_CHECK(out_fp8->is_cuda() && out_fp8->device() == q.device() && out_fp8->is_contiguous() &&
                            (out_fp8->scalar_type() == torch::kUInt8 ||
                             out_fp8->scalar_type() == torch::kFloat8_e4m3fn),
                        "out_fp8 must be contiguous CUDA uint8 or float8_e4m3fn on same device as q");
            TORCH_CHECK((reinterpret_cast<std::uintptr_t>(out_fp8->data_ptr()) % 16) == 0,
                        "out_fp8 data pointer must be 16-byte aligned");
            TORCH_CHECK(out_fp8->numel() >= static_cast<std::int64_t>(cap) * row_width,
                        "out_fp8 too small for cap=", cap);
            TORCH_CHECK(out_fp8_scales->is_cuda() && out_fp8_scales->device() == q.device() &&
                            out_fp8_scales->is_contiguous() &&
                            (out_fp8_scales->scalar_type() == torch::kInt32 ||
                             out_fp8_scales->scalar_type() == torch::kFloat32),
                        "out_fp8_scales must be contiguous CUDA int32 or float32 on same device as q");
            TORCH_CHECK((reinterpret_cast<std::uintptr_t>(out_fp8_scales->data_ptr()) % 4) == 0,
                        "out_fp8_scales data pointer must be 4-byte aligned");
            const std::int64_t k_chunks = row_width / 128;
            TORCH_CHECK(out_fp8_scales->numel() % k_chunks == 0,
                        "out_fp8_scales numel must be a multiple of ", k_chunks);
            const std::int64_t scale_rows = out_fp8_scales->numel() / k_chunks;
            const std::int64_t expected_scale_rows = ((static_cast<std::int64_t>(cap) + 127) / 128) * 128;
            TORCH_CHECK(scale_rows == expected_scale_rows,
                        "out_fp8_scales rows (", scale_rows, ") must equal align_up(cap, 128) = ", expected_scale_rows);
            out.ctx = static_cast<std::uint8_t*>(out_fp8->data_ptr());
            out.ctx_scales = reinterpret_cast<std::uint8_t*>(out_fp8_scales->data_ptr());
            out.scale_rows = static_cast<std::uint32_t>(scale_rows);
            // Trailing padded K128 scale slots [valid_rows, scale_rows) are zeroed
            // directly inside SparseMLA CTA (0,0,0), eliminating cudaMemset2DAsync!
        } else {
#ifdef KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ
            wo_t_aligned = ((static_cast<int>(cap) + 127) / 128) * 128;
            const bool out_bf16_is_zero_stride =
                out_bf16.defined() && out_bf16.dim() == 3 &&
                out_bf16.stride(0) == 0 && out_bf16.stride(1) == 0 && out_bf16.stride(2) == 0 &&
                out_bf16.size(0) == q_rows && out_bf16.size(1) == heads && out_bf16.size(2) == kHeadDim;
            const bool out_bf16_key_ok =
                out_bf16.is_contiguous() || (is_blk128_only && out_bf16_is_zero_stride);
            publish_wo_handoff =
                out_bf16.defined() &&
                out_bf16.is_cuda() &&
                out_bf16.device() == q.device() &&
                out_bf16.scalar_type() == torch::kBFloat16 &&
                out_bf16_key_ok &&
                (wo_t_aligned == (((static_cast<int>(q_rows) + 127) / 128) * 128));
            if (is_blk128_only) {
                TORCH_CHECK(publish_wo_handoff,
                            "CTX_FP8_BLK128 (fp8_only) without explicit out_fp8 requires contiguous or "
                            "zero-stride [T, H, 512] BF16 out_bf16 key on same device with matching 128-aligned rows");
            }
            attn_proj::invalidate_wo_a_fp8_handoff(device, stream);
            attn_proj::prepare_wo_a_fp8_buffers(
                device,
                static_cast<int>(cap),
                static_cast<int>(row_width),
                wo_t_aligned,
                stream,
                q.options(),
                wo_fp8_ptr,
                wo_sc_ptr,
                wo_fp8_owner,
                wo_sc_owner);
            // Trailing padded K128 scale slots [valid_rows, wo_t_aligned) are zeroed
            // directly inside SparseMLA CTA (0,0,0), eliminating 40-43x cudaMemset2DAsync/step!
            out.ctx = wo_fp8_ptr;
            out.ctx_scales = reinterpret_cast<std::uint8_t*>(wo_sc_ptr);
            out.scale_rows = static_cast<std::uint32_t>(wo_t_aligned);
#else
            TORCH_CHECK(false, "K128 FP8 handoff requires KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ=1 or explicit out_fp8/out_fp8_scales");
#endif
        }
    } else if (ctx_form_e == sm90a::SparseMlaCtxForm::fp8 || ctx_form_e == sm90a::SparseMlaCtxForm::both) {
        TORCH_CHECK(out_fp8.has_value() && out_fp8_scales.has_value(),
                    "out_fp8 and out_fp8_scales are required for FP8 output modes");
        TORCH_CHECK(out_fp8->is_cuda() && out_fp8->is_contiguous() &&
                        (out_fp8->scalar_type() == torch::kUInt8 || out_fp8->scalar_type() == torch::kFloat8_e4m3fn),
                    "out_fp8 must be contiguous CUDA uint8 or float8_e4m3fn");
        TORCH_CHECK(out_fp8->numel() >= static_cast<std::int64_t>(cap) * row_width,
                    "out_fp8 too small for cap=", cap);
        TORCH_CHECK(out_fp8_scales->is_cuda() && out_fp8_scales->scalar_type() == torch::kUInt8 &&
                        out_fp8_scales->is_contiguous(),
                    "out_fp8_scales must be contiguous CUDA uint8");
        const std::int64_t groups_per_row = row_width / sm90a::kSparseMlaCtxGroup;
        TORCH_CHECK(out_fp8_scales->numel() % groups_per_row == 0,
                    "out_fp8_scales numel must be a multiple of ", groups_per_row);
        const std::int64_t scale_rows = out_fp8_scales->numel() / groups_per_row;
        TORCH_CHECK(scale_rows >= cap, "out_fp8_scales rows (", scale_rows, ") < cap (", cap, ")");

        out.ctx = static_cast<std::uint8_t*>(out_fp8->data_ptr());
        out.ctx_scales = out_fp8_scales->data_ptr<std::uint8_t>();
        out.scale_rows = static_cast<std::uint32_t>(scale_rows);
    }

    // 1. Populate device SWA/prefix views unless already built in batch for this step.
    if (!use_precomputed_views) {
        const auto view_status = launch_build_mla_views(view_params, stream);
        TORCH_CHECK(view_status == cudaSuccess, "build_mla_views failed: ", cudaGetErrorString(view_status));
    }

    // 2. Launch the prepared SM90a Sparse MLA kernel (or Flat FP8 Shadow Prefill fast-path).
    bool launched_shadow = false;
    if (mode_e == sm90a::SparseMlaMode::prefill &&
        long_kv_e != sm90a::SparseMlaLongKv::none &&
        ctx_form_e == sm90a::SparseMlaCtxForm::bf16_raw &&
        shadow_kv.has_value() && shadow_scales.has_value() &&
        shadow_req_offsets.has_value() && shadow_req_lens.has_value() &&
        shadow_kv->numel() > 0 && shadow_scales->numel() > 0 &&
        shadow_req_offsets->numel() >= num_requests && shadow_req_lens->numel() >= num_requests) {
        TORCH_CHECK(shadow_kv->is_cuda() && shadow_kv->is_contiguous() && shadow_kv->dim() == 2 &&
                        (shadow_kv->scalar_type() == torch::kUInt8 ||
                         shadow_kv->scalar_type() == torch::kFloat8_e4m3fn ||
                         shadow_kv->scalar_type() == torch::kFloat16),
                    "shadow_kv must be contiguous CUDA 2D uint8/fp8/fp16");
        const std::int64_t sh_row_bytes = shadow_kv->size(1) * shadow_kv->element_size();
        TORCH_CHECK(sh_row_bytes == kHeadDim || sh_row_bytes == kHeadDim * 2,
                    "shadow_kv row size must be 512B (FP8) or 1024B (FP16)");
        const bool sh_is_fp16 = (sh_row_bytes == kHeadDim * 2);
        if (!sh_is_fp16) {
            TORCH_CHECK(shadow_scales->is_cuda() && shadow_scales->scalar_type() == torch::kFloat32 &&
                            shadow_scales->is_contiguous() && shadow_scales->numel() >= shadow_kv->size(0),
                        "shadow_scales must be contiguous CUDA float32 [>=total_rows]");
        }
        TORCH_CHECK(shadow_req_offsets->is_cuda() && shadow_req_offsets->scalar_type() == torch::kInt32 &&
                        shadow_req_offsets->is_contiguous(),
                    "shadow_req_offsets must be contiguous CUDA int32 [>=B]");
        TORCH_CHECK(shadow_req_lens->is_cuda() && shadow_req_lens->scalar_type() == torch::kInt32 &&
                        shadow_req_lens->is_contiguous(),
                    "shadow_req_lens must be contiguous CUDA int32 [>=B]");
        sm90a::ShadowKvInputs sh{};
        sh.kv = static_cast<const std::uint8_t*>(shadow_kv->data_ptr());
        sh.scales = sh_is_fp16 ? nullptr : shadow_scales->data_ptr<float>();
        sh.req_offsets = reinterpret_cast<const std::uint32_t*>(shadow_req_offsets->data_ptr<std::int32_t>());
        sh.req_lens = reinterpret_cast<const std::uint32_t*>(shadow_req_lens->data_ptr<std::int32_t>());
        sh.total_rows = static_cast<std::uint32_t>(shadow_kv->size(0));
        sh.dense_causal = dense_causal_long;
        sh.is_fp16 = sh_is_fp16;

        const auto sh_status = sm90a::launch_sparse_mla_fp8_shadow(
            static_cast<int>(tp), cap, in, out, sh, mla_ws, mla_ws_bytes, stream, prepared.plan.pdl);
        if (sh_status == cudaSuccess) {
            launched_shadow = true;
        } else if (sh_status != cudaErrorNotSupported) {
            TORCH_CHECK(false, "sparse_mla_fp8_shadow launch failed: ", cudaGetErrorString(sh_status));
        }
    }
    if (!launched_shadow &&
        tp == 4 &&
        mode_e != sm90a::SparseMlaMode::prefill &&
        long_kv_e != sm90a::SparseMlaLongKv::none &&
        ctx_form_e == sm90a::SparseMlaCtxForm::bf16_raw &&
        decode_shadow_kv.has_value() && decode_shadow_counts.has_value() && decode_shadow_masks.has_value() &&
        decode_shadow_kv->numel() > 0 && decode_shadow_counts->numel() >= num_requests &&
        decode_shadow_masks->numel() > 0) {
        TORCH_CHECK(decode_shadow_kv->is_cuda() && decode_shadow_kv->is_contiguous() && decode_shadow_kv->dim() == 2 &&
                        (decode_shadow_kv->scalar_type() == torch::kFloat16 ||
                         decode_shadow_kv->scalar_type() == torch::kUInt8),
                    "decode_shadow_kv must be contiguous CUDA 2D fp16 or uint8");
        const std::int64_t dsh_row_bytes = decode_shadow_kv->size(1) * decode_shadow_kv->element_size();
        TORCH_CHECK(dsh_row_bytes == kHeadDim * 2, "decode_shadow_kv row size must be 1024B (FP16)");
        TORCH_CHECK(decode_shadow_counts->is_cuda() && decode_shadow_counts->scalar_type() == torch::kInt32 &&
                        decode_shadow_counts->is_contiguous(),
                    "decode_shadow_counts must be contiguous CUDA int32 [>=B]");
        TORCH_CHECK(decode_shadow_masks->is_cuda() && decode_shadow_masks->scalar_type() == torch::kUInt8 &&
                        decode_shadow_masks->is_contiguous(),
                    "decode_shadow_masks must be contiguous CUDA uint8 [>=B*max_u]");
        const std::uint32_t dsh_total_rows = static_cast<std::uint32_t>(decode_shadow_kv->size(0));
        const std::uint32_t dsh_max_u = (num_requests > 0u) ? (dsh_total_rows / num_requests) : 0u;
        if (dsh_max_u > 0u && (dsh_max_u % 64u) == 0u &&
            decode_shadow_masks->numel() >= static_cast<std::int64_t>(num_requests) * dsh_max_u) {
            sm90a::DecodeShadowKvInputs dsh{};
            dsh.kv = static_cast<const std::uint8_t*>(decode_shadow_kv->data_ptr());
            dsh.union_counts = decode_shadow_counts->data_ptr<std::int32_t>();
            dsh.union_masks = decode_shadow_masks->data_ptr<std::uint8_t>();
            dsh.total_rows = dsh_total_rows;
            dsh.max_u = dsh_max_u;
            dsh.splits = static_cast<std::int32_t>(decode_shadow_splits);
            dsh.head_groups = (decode_shadow_head_groups == 2) ? 2 : 1;
            const std::int32_t inferred_r =
                (num_requests > 0u)
                    ? static_cast<std::int32_t>((cap + num_requests - 1u) / num_requests)
                    : 6;
            const std::int32_t explicit_max_r = std::max<std::int32_t>(
                static_cast<std::int32_t>(decode_shadow_max_r),
                static_cast<std::int32_t>(max_rows_per_req));
            dsh.max_rows_per_req =
                (explicit_max_r > 0)
                    ? std::max<std::int32_t>(explicit_max_r, inferred_r)
                    : (ragged_verify ? std::max<std::int32_t>(inferred_r, 6) : inferred_r);
            if (dsh.max_rows_per_req <= 6) {
                if (decode_shadow_split_ws.has_value() && decode_shadow_split_ws->numel() > 0) {
                    TORCH_CHECK(decode_shadow_split_ws->is_cuda() &&
                                    decode_shadow_split_ws->scalar_type() == torch::kUInt8 &&
                                    decode_shadow_split_ws->is_contiguous(),
                                "decode_shadow_split_ws must be contiguous CUDA uint8");
                    dsh.split_workspace = decode_shadow_split_ws->data_ptr();
                    dsh.split_workspace_bytes = static_cast<std::size_t>(decode_shadow_split_ws->numel());
                }
                const auto dsh_status = sm90a::launch_sparse_mla_decode_shadow(
                    static_cast<int>(tp), cap, in, out, dsh, mla_ws, mla_ws_bytes, stream, prepared.plan.pdl);
                if (dsh_status == cudaSuccess) {
                    launched_shadow = true;
                } else if (dsh_status != cudaErrorNotSupported) {
                    TORCH_CHECK(false, "sparse_mla_decode_shadow launch failed: ", cudaGetErrorString(dsh_status));
                }
            }
        }
    }
    if (!launched_shadow) {
        const auto launch_status = sm90a::launch_sparse_mla_prepared(
            prepared, cap, in, out, mla_ws, stream, prepared.plan.pdl);
        TORCH_CHECK(launch_status == cudaSuccess, "sparse_mla launch failed: ", cudaGetErrorString(launch_status));
    }

#ifdef KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ
    if (publish_wo_handoff) {
        attn_proj::publish_wo_a_fp8_handoff(
            device,
            out_bf16,
            static_cast<int>(q_rows),
            static_cast<int>(row_width),
            wo_t_aligned,
            stream,
            wo_fp8_ptr,
            wo_sc_ptr,
            std::move(wo_fp8_owner),
            std::move(wo_sc_owner),
            /*bf16_written=*/!is_blk128_only);
    } else if (out.ctx_bf16.data != nullptr) {
        attn_proj::mark_wo_a_bf16_written(device, out_bf16, stream);
    }
#endif
}

}  // namespace

void register_mla_ops(torch::Library& m) {
    m.def("pack_indexer_topk(Tensor topk_indices, Tensor(a!) topk_positions_out, Tensor(b!) topk_counts_out) -> ()");
    m.impl("pack_indexer_topk", torch::kCUDA, &pack_indexer_topk_op);

    m.def("sparse_mla_prepare(int mode, int long_kv, int tp, int max_rows, int max_visible, int ctx_form) -> int");
    m.impl("sparse_mla_prepare", &sparse_mla_prepare_op);

    m.def("sparse_mla_workspace_info(int mode, int long_kv, int tp, int max_rows, int max_visible, int ctx_form, int num_requests=0, bool ragged_verify=False, int max_rows_per_req=0) -> (int, int)");
    m.impl("sparse_mla_workspace_info", &sparse_mla_workspace_info_op);

    m.def("sparse_mla_plan_cache_stats() -> (int, int, int)");
    m.impl("sparse_mla_plan_cache_stats", &sparse_mla_plan_cache_stats_op);

    m.def("sparse_mla_breakpoints(int mode, int long_kv, int tp, int ctx_form, int rows_per_req=0) -> (int[], int[])");
    m.impl("sparse_mla_breakpoints", &sparse_mla_breakpoints_op);

    m.def("mla_batch_views_bytes(int max_requests, int num_layers, bool shared_curr=False) -> int");
    m.impl("mla_batch_views_bytes", &mla_batch_views_bytes_op);

    m.def(
        "build_mla_views_batch("
        "Tensor layer_ring_ptrs, int cut_layer, "
        "Tensor swa_hist_slot_ids, Tensor swa_early_valid_begin, Tensor swa_early_valid_end, "
        "Tensor? swa_late_valid_begin, Tensor? swa_late_valid_end, "
        "Tensor? swa_shared_curr_rings, Tensor swa_curr_slot_ids, "
        "int swa_hist_cap, int swa_curr_cap, int swa_hist_stride_bytes, int swa_curr_stride_bytes, "
        "Tensor? page_table, Tensor? page_counts, Tensor? committed_tokens, "
        "Tensor(a!) views_out, Tensor? page_table_slot_ids=None"
        ") -> ()");
    m.impl("build_mla_views_batch", torch::kCUDA, &build_mla_views_batch_op);

    m.def(
        "mla_build_fp8_shadow_kv("
        "Tensor latent_cache, int latent_page_stride_bytes, "
        "Tensor page_table, Tensor page_counts, Tensor committed_tokens, Tensor? query_spans, "
        "int tokens_per_page, int compress_ratio, "
        "Tensor(a!) shadow_kv_out, Tensor(b!) shadow_scales_out, "
        "Tensor(c!) req_offsets_out, Tensor(d!) req_lens_out"
        ") -> ()");
    m.impl("mla_build_fp8_shadow_kv", torch::kCUDA, &mla_build_fp8_shadow_kv_op);

    m.def(
        "mla_gather_topk_union_shadow_kv("
        "Tensor latent_cache, int latent_page_stride_bytes, "
        "Tensor page_table, Tensor page_counts, Tensor? committed_tokens, "
        "Tensor query_spans, Tensor topk_positions, Tensor topk_counts, "
        "int tokens_per_page, int compress_ratio, int max_u, "
        "Tensor(a!) shadow_kv_out, Tensor(b!) union_counts_out, Tensor(c!) union_masks_out, "
        "Tensor? page_table_slot_ids=None, Tensor? device_rows=None, Tensor? device_requests=None, "
        "int cap_rows=0"
        ") -> ()");
    m.impl("mla_gather_topk_union_shadow_kv", torch::kCUDA, &mla_gather_topk_union_shadow_kv_op);

    m.def("mla_decode_shadow_split_workspace_bytes(int tp, int max_rows, int splits) -> int");
    m.impl("mla_decode_shadow_split_workspace_bytes", &mla_decode_shadow_split_workspace_bytes_op);

    m.def(
        "sparse_mla_forward("
        "int mode, int long_kv, int tp, int ctx_form, int max_rows, int max_visible, "
        "Tensor q, Tensor sink, Tensor rope, Tensor query_spans, Tensor row_requests, "
        "Tensor swa_hist_rings, Tensor swa_hist_slot_ids, Tensor swa_hist_valid_begin, Tensor swa_hist_valid_end, "
        "Tensor swa_curr_rings, Tensor swa_curr_slot_ids, "
        "int swa_hist_cap, int swa_curr_cap, int swa_hist_stride_bytes, int swa_curr_stride_bytes, "
        "Tensor? page_table, Tensor? page_counts, Tensor? committed_tokens, int tokens_per_page, "
        "Tensor? latent_cache, int latent_page_stride_bytes, "
        "Tensor? topk_positions, Tensor? topk_counts, Tensor? query_tiles, "
        "Tensor? device_rows, Tensor? device_requests, "
        "Tensor(a!) workspace, Tensor(b!) out_bf16, Tensor(c!)? out_fp8, Tensor(d!)? out_fp8_scales, "
        "Tensor? precomputed_views=None, int view_layer_index=0, int view_num_layers=0, bool view_shared_curr=False, "
        "Tensor? shadow_kv=None, Tensor? shadow_scales=None, "
        "Tensor? shadow_req_offsets=None, Tensor? shadow_req_lens=None, bool dense_causal_long=False, "
        "Tensor? page_table_slot_ids=None, "
        "Tensor? decode_shadow_kv=None, Tensor? decode_shadow_counts=None, "
        "Tensor? decode_shadow_masks=None, Tensor? decode_shadow_split_ws=None, "
        "int decode_shadow_splits=1, bool ragged_verify=False, "
        "int decode_shadow_head_groups=0, int decode_shadow_max_r=0, "
        "int max_rows_per_req=0"
        ") -> ()");
    m.impl("sparse_mla_forward", torch::kCUDA, &sparse_mla_forward_op);
}

}  // namespace keel_deepseek_v41
