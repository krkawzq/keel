#include "sparse_mla.h"
#include "sparse_mla_instances.h"
#include "sparse_mla_rows.cuh"
#include "sparse_mla_swap_mr_launch.cuh"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iterator>
#include <map>
#include <mutex>

#ifndef DEEPSEEK_V41_SPARSE_MLA_DISPATCH_S16_SPLIT
#define DEEPSEEK_V41_SPARSE_MLA_DISPATCH_S16_SPLIT 1
#endif
#ifndef DEEPSEEK_V41_SPARSE_MLA_DISPATCH_ROWS
#define DEEPSEEK_V41_SPARSE_MLA_DISPATCH_ROWS 1
#endif

namespace deepseek_v41::kernels::sm90a {
namespace {

using namespace sparse_mla;

int cluster_capacity(int size);

bool is_cluster(SparseMlaReduce reduce) {
    return reduce == SparseMlaReduce::cluster || reduce == SparseMlaReduce::cluster_push;
}

bool supports_grid(const SparseMlaPlan& plan, std::uint32_t) {
    if (is_cluster(plan.reduce)) return cluster_capacity(plan.splits) != 0;
    return true;
}

std::uint32_t kernel_splits(const SparseMlaPlan& plan) {
    return plan.reduce == SparseMlaReduce::none ? 1u : static_cast<std::uint32_t>(plan.splits);
}

SparseMlaCtxForm ctx_form(const SparseMlaOutputs& out) {
    if (out.bf16_raw) return SparseMlaCtxForm::bf16_raw;
    if (out.ctx_bf16.data == nullptr) return SparseMlaCtxForm::fp8;
    return out.ctx == nullptr ? SparseMlaCtxForm::bf16 : SparseMlaCtxForm::both;
}

template <int Heads>
cudaError_t dispatch_swap_rd(const SparseMlaPlan& plan, const LaunchSpec& spec) {
    if (plan.codec != SparseMlaCodec::b1 || plan.domain != SparseMlaDomain::fp16 ||
        plan.gather != SparseMlaGather::cp_async || plan.dim_split != 1) {
        return cudaErrorNotSupported;
    }
    if (plan.tile_groups == 2) {
        return prepare_swap_rd<Heads, true, 1, 2, false, true, 0>(spec);
    }
    if (plan.tile_groups == 1) {
        return prepare_swap_rd<Heads, true, 1, 1, false, true, 0>(spec);
    }
    return cudaErrorNotSupported;
}

bool uses_split_options(const SparseMlaPlan& plan) {
    return plan.family == SparseMlaFamily::swap_s16 &&
           (plan.fused_tail || plan.swa_last || plan.head_groups != 1);
}

template <int Heads, int HeadGroups, bool SwaLast>
cudaError_t dispatch_split_kind(const SparseMlaPlan& plan, const LaunchSpec& spec) {
    switch (plan.reduce) {
        case SparseMlaReduce::cluster:
            return prepare_swap_s16_split<Heads, true, 2, true, 0, SparseMlaReduce::cluster, SwaLast, HeadGroups, true>(
                spec);
        case SparseMlaReduce::last_cta:
            return prepare_swap_s16_split<Heads, true, 2, true, 0, SparseMlaReduce::last_cta, SwaLast, HeadGroups, true>(
                spec);
        default:
            return cudaErrorNotSupported;
    }
}

template <int Heads, int HeadGroups>
cudaError_t dispatch_split(const SparseMlaPlan& plan, const LaunchSpec& spec) {
    if (plan.swa_last) {
        return dispatch_split_kind<Heads, HeadGroups, true>(plan, spec);
    }
    return dispatch_split_kind<Heads, HeadGroups, false>(plan, spec);
}

bool split_options_supported(const SparseMlaPlan& plan) {
    const bool codec = plan.codec == SparseMlaCodec::b1 && plan.domain == SparseMlaDomain::fp16;
    const bool heads = plan.head_groups == 1 || (plan.head_groups == 2 && plan.tp == 4);
    const bool reduce_ok =
        plan.reduce == SparseMlaReduce::last_cta || plan.reduce == SparseMlaReduce::cluster;
    return codec && heads && !plan.persistent && plan.gather == SparseMlaGather::cp_async &&
           plan.fused_tail && plan.rows_per_cta == 1 && plan.decoders == 2 && reduce_ok &&
           plan.splits >= 1 && plan.splits <= 10;
}

// Opt-in Prefill FP8 QK^T / PV path (KEEL_DEEPSEEK_V41_MLA_PREFILL_FP8_QK=1).
// Default stays on FP16 RowsS16 because SM90a Prefill SparseMLA is non-Tensor-Core bound.
bool use_prefill_fp8_qk() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MLA_PREFILL_FP8_QK");
    if (!s || !s[0]) return false;
    return std::atoi(s) != 0;
}

enum class PrefillBm64Env : std::uint8_t { off, on, auto_mode };

PrefillBm64Env prefill_bm64_env() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64");
    if (!s || !s[0]) return PrefillBm64Env::auto_mode;
    if (s[0] == '0' || s[0] == 'f' || s[0] == 'F' || (s[0] == 'o' && s[1] == 'f')) {
        return PrefillBm64Env::off;
    }
    if (s[0] == '1' || s[0] == 't' || s[0] == 'T' || (s[0] == 'o' && s[1] == 'n')) {
        return PrefillBm64Env::on;
    }
    return PrefillBm64Env::auto_mode;
}

template <int Heads, int R>
cudaError_t prepare_rows_fp8_qk(const LaunchSpec& spec) {
    using K = rows::RowsFp8Qk<Heads, R, rows::LongCodecId::b1, rows::CtxForm::bf16_raw>;
    auto& launch = *spec.prepared;
    launch.grid = dim3((spec.cap + R - 1) / R + spec.in->request_count);
    launch.block = dim3(K::kThreads);
    launch.dynamic_smem = K::kSharedBytes;
    return prepare_kernel(rows::rows_kernel<K>, 0, launch);
}

cudaError_t prepare_rows_fp8_qk_plan(int heads, int r, const LaunchSpec& spec) {
    if (heads == 16) {
        if (r == 1) return prepare_rows_fp8_qk<16, 1>(spec);
        if (r == 2) return prepare_rows_fp8_qk<16, 2>(spec);
        if (r == 4) return prepare_rows_fp8_qk<16, 4>(spec);
    } else if (heads == 8) {
        if (r == 1) return prepare_rows_fp8_qk<8, 1>(spec);
        if (r == 2) return prepare_rows_fp8_qk<8, 2>(spec);
        if (r == 4) return prepare_rows_fp8_qk<8, 4>(spec);
        if (r == 8) return prepare_rows_fp8_qk<8, 8>(spec);
    }
    return cudaErrorNotSupported;
}

cudaError_t prepare_instance(const SparseMlaPlan& plan, const LaunchSpec& spec) {
    if (plan.debug) return cudaErrorNotSupported;
    if (plan.family == SparseMlaFamily::swap_mr) return prepare_swap_mr(plan, spec);
    if (plan.family == SparseMlaFamily::swap_rd) {
        return plan.tp == 4 ? dispatch_swap_rd<16>(plan, spec) : dispatch_swap_rd<8>(plan, spec);
    }
    if (uses_split_options(plan)) {
        if (plan.tp == 8) return dispatch_split<8, 1>(plan, spec);
        return plan.head_groups == 2 ? dispatch_split<8, 2>(plan, spec) : dispatch_split<16, 1>(plan, spec);
    }
    if (plan.family == SparseMlaFamily::prefill_bm64) {
        if (plan.codec != SparseMlaCodec::b1 || plan.domain != SparseMlaDomain::fp16 ||
            plan.ctx_form != SparseMlaCtxForm::bf16_raw) {
            return cudaErrorNotSupported;
        }
        return prepare_prefill_bm64_plan(sparse_mla_heads(plan.tp), plan.rows_per_cta, spec);
    }
    if (plan.family == SparseMlaFamily::rows_s16) {
        if (plan.domain == SparseMlaDomain::fp8_qk) {
            if (plan.codec != SparseMlaCodec::b1 || plan.ctx_form != SparseMlaCtxForm::bf16_raw) {
                return cudaErrorNotSupported;
            }
            return prepare_rows_fp8_qk_plan(sparse_mla_heads(plan.tp), plan.rows_per_cta, spec);
        }
        return prepare_rows_plan(sparse_mla_heads(plan.tp), plan.rows_per_cta, static_cast<int>(plan.codec), spec,
                                 false);
    }
    return cudaErrorNotSupported;
}

}  // namespace

bool sparse_mla_supported(const SparseMlaPlan& plan, SparseMlaMode mode, SparseMlaLongKv long_kv) {
    if (plan.debug) return false;
    if (plan.family == SparseMlaFamily::swap_mr) return swap_mr_supported(plan, mode, long_kv);
    if (plan.tp != 4 && plan.tp != 8) return false;
    if (plan.family == SparseMlaFamily::swap_rd) {
        return plan.rows_per_cta == 1 && (plan.tile_groups == 1 || plan.tile_groups == 2) &&
               plan.dim_split == 1 && plan.stages == 4 && plan.codec == SparseMlaCodec::b1 &&
               plan.domain == SparseMlaDomain::fp16 && plan.gather == SparseMlaGather::cp_async &&
               (plan.reduce == SparseMlaReduce::none || plan.reduce == SparseMlaReduce::last_cta) &&
               plan.splits >= 1 && plan.splits <= 10;
    }
    if (uses_split_options(plan)) return split_options_supported(plan);
    if (plan.family == SparseMlaFamily::prefill_bm64) {
        return mode == SparseMlaMode::prefill &&
               prefill_bm64_supported(sparse_mla_heads(plan.tp), plan.rows_per_cta) &&
               plan.codec == SparseMlaCodec::b1 && plan.domain == SparseMlaDomain::fp16 &&
               plan.ctx_form == SparseMlaCtxForm::bf16_raw &&
               plan.splits == 1 && plan.reduce == SparseMlaReduce::none;
    }
    if (plan.family == SparseMlaFamily::rows_s16) {
        const bool domain_ok =
            (plan.domain == SparseMlaDomain::fp16) ||
            (plan.domain == SparseMlaDomain::fp8_qk && mode == SparseMlaMode::prefill && plan.rows_per_cta != 5);
        return rows_supported(sparse_mla_heads(plan.tp), plan.rows_per_cta) &&
               plan.codec == SparseMlaCodec::b1 && domain_ok &&
               plan.splits == 1 && plan.reduce == SparseMlaReduce::none;
    }
    return false;
}

SparseMlaInstanceId sparse_mla_instance_id(const SparseMlaPlan& plan) {
    SparseMlaInstanceId id{plan.family, plan.domain, plan.codec, SparseMlaGather::bulk, SparseMlaReduce::none,
                           plan.tp, 1, 1, 1, 2, 1, false, false, false, SparseMlaCtxForm::fp8, plan.debug};
    switch (plan.family) {
        case SparseMlaFamily::swap_rd:
            id.gather = plan.gather;
            id.tile_groups = plan.tile_groups;
            id.dim_split = plan.dim_split;
            break;
        case SparseMlaFamily::swap_s16:
            id.gather = plan.gather;
            id.reduce = plan.reduce;
            id.decoders = plan.decoders;
            id.head_groups = plan.head_groups;
            id.swa_last = plan.swa_last;
            id.fused_tail = plan.fused_tail;
            id.persistent = plan.persistent;
            break;
        case SparseMlaFamily::prefill_bm64:
        case SparseMlaFamily::rows_s16:
            id.rows_per_cta = plan.rows_per_cta;
            id.ctx_form = plan.ctx_form;
            break;
        case SparseMlaFamily::swap_mr:
            id.rows_per_cta = plan.rows_per_cta;
            id.head_groups = plan.head_groups;
            id.reduce = plan.reduce;
            id.stages = plan.stages;
            break;
        default:
            break;
    }
    return id;
}

std::size_t sparse_mla_workspace_bytes(const SparseMlaPlan& plan, std::uint32_t max_rows) {
    if (plan.family == SparseMlaFamily::swap_mr) return swap_mr_workspace(plan, max_rows);
    if (plan.family == SparseMlaFamily::prefill_bm64) {
        return prefill_bm64_workspace_bytes(max_rows);
    }
    if (plan.family == SparseMlaFamily::rows_s16) {
        return rows_workspace_bytes(sparse_mla_heads(plan.tp), plan.rows_per_cta);
    }
    if (kernel_splits(plan) <= 1 || is_cluster(plan.reduce)) {
        return 0;
    }
    if (plan.family == SparseMlaFamily::swap_s16) {
        if (plan.tp == 8) return swap_s16_split_workspace<8, 1>(max_rows, plan.splits);
        return plan.head_groups == 2 ? swap_s16_split_workspace<8, 2>(max_rows, plan.splits)
                                     : swap_s16_split_workspace<16, 1>(max_rows, plan.splits);
    }
    if (plan.family == SparseMlaFamily::swap_rd) {
        return plan.tp == 4 ? swap_rd_workspace<16, 1>(max_rows, plan.splits)
                            : swap_rd_workspace<8, 1>(max_rows, plan.splits);
    }
    return 0;
}

std::size_t sparse_mla_flag_bytes(const SparseMlaPlan& plan, std::uint32_t max_rows) {
    if (kernel_splits(plan) <= 1 || is_cluster(plan.reduce) ||
        plan.family == SparseMlaFamily::rows_s16 ||
        plan.family == SparseMlaFamily::prefill_bm64) {
        return 0;
    }
    if (plan.reduce == SparseMlaReduce::last_cta) {
        const std::size_t slots = static_cast<std::size_t>(max_rows) *
                                  static_cast<std::size_t>(plan.head_groups) *
                                  static_cast<std::size_t>(plan.splits);
        return (slots * sizeof(std::uint32_t) + 255) / 256 * 256;
    }
    return 0;
}

std::optional<SparseMlaArgs> bind_sparse_mla(const SparseMlaPlan& plan, std::uint32_t cap,
                                             const SparseMlaInputs& in, const SparseMlaOutputs& out,
                                             void* workspace, std::size_t workspace_bytes,
                                             const SparseMlaDebug* debug) {
    if (!sparse_mla_supported(plan, in.mode, in.long_kv)) return std::nullopt;
    if (in.long_kv != SparseMlaLongKv::none) {
        const std::uint32_t ratio = (in.long_kv == SparseMlaLongKv::c2) ? 2u : 1u;
        if (!valid_sparse_mla_page_params(in.pages.tokens_per_page, ratio)) return std::nullopt;
    }
    if (cap == 0 || cap > kSparseMlaMaxRows || in.row_count > cap || in.request_count > kSparseMlaMaxRows)
        return std::nullopt;
    if (reinterpret_cast<std::uintptr_t>(in.device_rows) % alignof(std::uint32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(in.device_requests) % alignof(std::uint32_t) != 0)
        return std::nullopt;
    const bool with_debug = debug != nullptr && debug->logits != nullptr;
    if (with_debug) return std::nullopt;

    if (out.bf16_raw) {
        if (out.fp8_blk128) {
            if (out.ctx == nullptr || out.ctx_scales == nullptr || out.scale_rows < cap) return std::nullopt;
            if (plan.family == SparseMlaFamily::swap_rd && plan.dim_split != 1) return std::nullopt;
        } else {
            if (out.ctx_bf16.data == nullptr) return std::nullopt;
        }
    } else {
        if (out.ctx == nullptr && out.ctx_bf16.data == nullptr) return std::nullopt;
        if (out.ctx != nullptr && (out.ctx_scales == nullptr || out.scale_rows < cap)) return std::nullopt;
    }
    if ((plan.family == SparseMlaFamily::rows_s16 || plan.family == SparseMlaFamily::prefill_bm64) &&
        plan.ctx_form != ctx_form(out)) {
        return std::nullopt;
    }
    if (!supports_grid(plan, cap)) return std::nullopt;

    const auto bytes = ((plan.family == SparseMlaFamily::rows_s16 || plan.family == SparseMlaFamily::prefill_bm64) &&
                        in.long_kv == SparseMlaLongKv::none)
                           ? 0
                           : sparse_mla_workspace_bytes(plan, cap);
    if (bytes > workspace_bytes ||
        (bytes != 0 && (workspace == nullptr || reinterpret_cast<std::uintptr_t>(workspace) % 256 != 0))) {
        return std::nullopt;
    }

    SparseMlaArgs args;
    args.plan_ = plan;
    args.inputs_ = in;
    args.outputs_ = out;
    args.workspace_ = static_cast<std::uint8_t*>(workspace);
    args.cap_ = cap;
    args.debug_logits_ = nullptr;
    return args;
}

cudaError_t prepare_sparse_mla(SparseMlaArgs& args, cudaStream_t stream) {
    PreparedLaunch prepared;
    const LaunchSpec spec{&args.inputs_, &args.outputs_, args.workspace_, 0, kernel_splits(args.plan_),
                          args.debug_logits_, args.plan_.pdl, stream, args.cap_, &prepared};
    args.kernel_ = nullptr;
    const auto status = prepare_instance(args.plan_, spec);
    if (status != cudaSuccess) return status;
    args.kernel_ = prepared.kernel;
    args.grid_ = prepared.grid;
    args.block_ = prepared.block;
    args.dynamic_smem_ = prepared.dynamic_smem;
    args.cluster_ = prepared.cluster;
    return cudaSuccess;
}

cudaError_t launch_sparse_mla(const SparseMlaArgs& args, cudaStream_t stream, bool pdl) {
    if (args.kernel_ == nullptr) return cudaErrorInvalidValue;
    const PreparedLaunch launch{args.kernel_, args.grid_, args.block_, args.dynamic_smem_, args.cluster_};
    pdl = pdl && args.plan_.pdl;
    if (args.plan_.family == SparseMlaFamily::prefill_bm64) {
        return launch_prefill_bm64(launch, args.plan_.rows_per_cta, args.inputs_, args.outputs_,
                                   args.workspace_, args.cap_, stream, pdl);
    }
    if (args.plan_.family == SparseMlaFamily::rows_s16) {
        rows::Arguments params{args.inputs_, args.outputs_, args.debug_logits_,
                               reinterpret_cast<std::uint32_t*>(args.workspace_)};
        auto cap = args.cap_;
        return enqueue_prepared(launch, stream, pdl, params, cap);
    }
    KernelArguments params{args.inputs_, args.outputs_, args.workspace_, kernel_splits(args.plan_),
                           args.debug_logits_, args.cap_};
    return enqueue_prepared(launch, stream, pdl, params);
}

namespace {
SparseMlaClusterCapacities cluster_capacities();
}  // namespace

cudaError_t prepare_sparse_mla_template(const SparseMlaPlan& plan, std::uint32_t cap,
                                        std::uint32_t request_count, cudaStream_t stream,
                                        SparseMlaPreparedPlan& out) {
    SparseMlaInputs dummy_in{};
    dummy_in.row_count = cap;
    dummy_in.request_count = request_count;
    // Sentinel pointers only used for plan-selection checks in prepare_*.
    static const context::QuerySpan kDummySpan{};
    dummy_in.query_spans = &kDummySpan;

    SparseMlaOutputs dummy_out{};
    static std::uint8_t kDummyByte = 0;
    static context::Bf16Bits kDummyBf16 = 0;
    switch (plan.ctx_form) {
        case SparseMlaCtxForm::bf16_raw:
            dummy_out.bf16_raw = true;
            dummy_out.ctx_bf16 = {&kDummyBf16, 1};
            break;
        case SparseMlaCtxForm::fp8:
            dummy_out.ctx = &kDummyByte;
            dummy_out.ctx_scales = &kDummyByte;
            dummy_out.scale_rows = cap;
            break;
        case SparseMlaCtxForm::bf16:
            dummy_out.ctx_bf16 = {&kDummyBf16, 1};
            break;
        case SparseMlaCtxForm::both:
            dummy_out.ctx = &kDummyByte;
            dummy_out.ctx_scales = &kDummyByte;
            dummy_out.scale_rows = cap;
            dummy_out.ctx_bf16 = {&kDummyBf16, 1};
            break;
    }

    PreparedLaunch prepared{};
    const LaunchSpec spec{&dummy_in, &dummy_out, nullptr, 0, kernel_splits(plan),
                          nullptr, plan.pdl, nullptr, cap, &prepared};
    const auto status = prepare_instance(plan, spec);
    if (status != cudaSuccess) return status;

    out.plan = plan;
    out.kernel = prepared.kernel;
    out.grid = prepared.grid;
    out.block = prepared.block;
    out.dynamic_smem = prepared.dynamic_smem;
    out.cluster = prepared.cluster;
    out.workspace_bytes = sparse_mla_workspace_bytes(plan, cap);
    out.flag_bytes = sparse_mla_flag_bytes(plan, cap);
    out.tail_sms = 0;
    out.num_tail_plans = 0;

    // Pre-prepare zero-workspace DSMEM cluster-split tail kernels for single-split SwapS16 so
    // partial waves beyond full SM multiples split across idle SMs without graph-capture attrs.
    if (plan.family == SparseMlaFamily::swap_s16 && kernel_splits(plan) == 1u &&
        plan.head_groups == 1 && !plan.persistent && (plan.tp == 4 || plan.tp == 8)) {
        const auto capacities = cluster_capacities();
        const std::uint32_t sms = static_cast<std::uint32_t>(capacities[1]);
        if (sms > 0u) {
            out.tail_sms = sms;
            struct TailChoice { int splits; int head_groups; };
            constexpr TailChoice kTp4Tails[] = {{10, 2}, {5, 2}, {10, 1}, {5, 1}, {4, 1}};
            constexpr TailChoice kTp8Tails[] = {{10, 1}, {5, 1}, {4, 1}};
            const TailChoice* choices = (plan.tp == 4) ? kTp4Tails : kTp8Tails;
            const std::size_t count = (plan.tp == 4) ? std::size(kTp4Tails) : std::size(kTp8Tails);
            constexpr int kLongTiles = kSparseMlaTopK / 64;
            for (std::size_t i = 0; i < count && out.num_tail_plans < SparseMlaPreparedPlan::kMaxTailClusterPlans; ++i) {
                const int sp = choices[i].splits;
                const int hg = choices[i].head_groups;
                const int max_cl = capacities[sp];
                if (max_cl <= 0) continue;
                SparseMlaPlan tplan = plan;
                tplan.splits = sp;
                tplan.head_groups = hg;
                tplan.reduce = SparseMlaReduce::cluster;
                tplan.swa_last = (kLongTiles % sp != 0);
                tplan.fused_tail = true;
                if (!sparse_mla_supported(tplan, SparseMlaMode::verify, SparseMlaLongKv::c1)) continue;
                PreparedLaunch tprep{};
                const LaunchSpec tspec{&dummy_in, &dummy_out, nullptr, 0, static_cast<std::uint32_t>(sp),
                                       nullptr, tplan.pdl, nullptr, 1u, &tprep};
                if (prepare_instance(tplan, tspec) == cudaSuccess && tprep.kernel != nullptr) {
                    auto& dst = out.tail_plans[out.num_tail_plans++];
                    dst.kernel = tprep.kernel;
                    dst.block = tprep.block;
                    dst.dynamic_smem = tprep.dynamic_smem;
                    dst.splits = static_cast<std::uint32_t>(sp);
                    dst.head_groups = static_cast<std::uint32_t>(hg);
                    dst.max_clusters = static_cast<std::uint32_t>(max_cl);
                }
            }
        }
    }
    return cudaSuccess;
}

cudaError_t launch_sparse_mla_prepared(const SparseMlaPreparedPlan& prepared, std::uint32_t cap,
                                       const SparseMlaInputs& inputs, const SparseMlaOutputs& outputs,
                                       void* workspace, cudaStream_t stream, bool pdl) {
    if (prepared.kernel == nullptr) return cudaErrorInvalidValue;
    if (inputs.long_kv != SparseMlaLongKv::none) {
        const std::uint32_t ratio = (inputs.long_kv == SparseMlaLongKv::c2) ? 2u : 1u;
        if (!valid_sparse_mla_page_params(inputs.pages.tokens_per_page, ratio)) {
            return cudaErrorInvalidValue;
        }
    }
    PreparedLaunch launch{prepared.kernel, prepared.grid, prepared.block, prepared.dynamic_smem, prepared.cluster};
    if (prepared.plan.family == SparseMlaFamily::rows_s16 ||
        prepared.plan.family == SparseMlaFamily::prefill_bm64) {
        const auto r = static_cast<std::uint32_t>(prepared.plan.rows_per_cta);
        launch.grid = dim3((cap + r - 1) / r + inputs.request_count);
    } else if (prepared.plan.family == SparseMlaFamily::swap_mr) {
        launch.grid.x = inputs.request_count;
    } else if (!prepared.plan.persistent) {
        launch.grid.x = cap;
    }
    pdl = pdl && prepared.plan.pdl;
    if (prepared.plan.family == SparseMlaFamily::prefill_bm64) {
        return launch_prefill_bm64(launch, prepared.plan.rows_per_cta, inputs, outputs,
                                   workspace, cap, stream, pdl);
    }
    if (prepared.plan.family == SparseMlaFamily::rows_s16) {
        rows::Arguments params{inputs, outputs, nullptr, reinterpret_cast<std::uint32_t*>(workspace)};
        auto cap_arg = cap;
        return enqueue_prepared(launch, stream, pdl, params, cap_arg);
    }
    if (prepared.num_tail_plans > 0 && prepared.tail_sms > 0u &&
        inputs.long_kv != SparseMlaLongKv::none && cap > prepared.tail_sms) {
        const std::uint32_t tail_rows = cap % prepared.tail_sms;
        if (tail_rows > 0u) {
            const SparseMlaTailClusterPlan* chosen_tail = nullptr;
            for (int i = 0; i < prepared.num_tail_plans; ++i) {
                const auto& cand = prepared.tail_plans[i];
                if (tail_rows * cand.head_groups <= cand.max_clusters) {
                    chosen_tail = &cand;
                    break;
                }
            }
            if (chosen_tail != nullptr) {
                const std::uint32_t main_rows = cap - tail_rows;
                launch.grid.x = main_rows;
                KernelArguments main_params{inputs, outputs, static_cast<std::uint8_t*>(workspace),
                                            kernel_splits(prepared.plan), nullptr, cap, 0u};
                const auto st = enqueue_prepared(launch, stream, pdl, main_params);
                if (st != cudaSuccess) return st;
                PreparedLaunch tail_launch{
                    chosen_tail->kernel,
                    dim3(tail_rows, chosen_tail->splits, chosen_tail->head_groups),
                    chosen_tail->block,
                    chosen_tail->dynamic_smem,
                    chosen_tail->splits};
                KernelArguments tail_params{inputs, outputs, static_cast<std::uint8_t*>(workspace),
                                            chosen_tail->splits, nullptr, cap, main_rows};
                return enqueue_prepared(tail_launch, stream, pdl, tail_params);
            }
        }
    }
    KernelArguments params{inputs, outputs, static_cast<std::uint8_t*>(workspace),
                           kernel_splits(prepared.plan), nullptr, cap, 0u};
    return enqueue_prepared(launch, stream, pdl, params);
}

cudaError_t launch_sparse_mla(const SparseMlaPlan& plan, const SparseMlaInputs& inputs,
                              const SparseMlaOutputs& outputs, void* workspace, std::size_t workspace_bytes,
                              cudaStream_t stream, const SparseMlaDebug* debug) {
    if (!sparse_mla_supported(plan, inputs.mode, inputs.long_kv)) return cudaErrorNotSupported;
    if (inputs.long_kv != SparseMlaLongKv::none) {
        const std::uint32_t ratio = (inputs.long_kv == SparseMlaLongKv::c2) ? 2u : 1u;
        if (!valid_sparse_mla_page_params(inputs.pages.tokens_per_page, ratio)) return cudaErrorInvalidValue;
    }
    if (inputs.row_count == 0) return cudaSuccess;
    if (!supports_grid(plan, inputs.row_count)) return cudaErrorNotSupported;
    auto fixed_plan = plan;
    fixed_plan.ctx_form = ctx_form(outputs);
    auto args = bind_sparse_mla(fixed_plan, inputs.row_count, inputs, outputs, workspace, workspace_bytes, debug);
    if (!args) return cudaErrorInvalidValue;
    const auto status = prepare_sparse_mla(*args, stream);
    if (status != cudaSuccess) return status;
    return launch_sparse_mla(*args, stream, plan.pdl);
}

namespace {

__global__ void sparse_mla_cluster_probe() {}

int query_cluster_capacity(int size) {
    constexpr int kProbeSmem = 160 * 1024;
    if (cudaFuncSetAttribute(sparse_mla_cluster_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, kProbeSmem) !=
        cudaSuccess)
        return 0;
    if (size > 8 &&
        cudaFuncSetAttribute(sparse_mla_cluster_probe, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) !=
            cudaSuccess)
        return 0;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1, size);
    config.blockDim = dim3(512);
    config.dynamicSmemBytes = kProbeSmem;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim = {1, static_cast<unsigned>(size), 1};
    config.attrs = &attribute;
    config.numAttrs = 1;
    int clusters = 0;
    return cudaOccupancyMaxActiveClusters(&clusters, sparse_mla_cluster_probe, &config) == cudaSuccess ? clusters : 0;
}

constexpr int kMaxClusterSize = 10;
struct ClusterCapacityCache {
    std::mutex mutex;
    std::map<int, SparseMlaClusterCapacities> by_device;
};

ClusterCapacityCache& cluster_capacity_cache() {
    static ClusterCapacityCache state;
    return state;
}

SparseMlaClusterCapacities cluster_capacities() {
    static_assert(std::tuple_size_v<SparseMlaClusterCapacities> == kMaxClusterSize + 1);
    int device;
    if (cudaGetDevice(&device) != cudaSuccess) return {};
    auto& state = cluster_capacity_cache();
    const std::lock_guard lock(state.mutex);
    auto it = state.by_device.find(device);
    if (it == state.by_device.end()) {
        SparseMlaClusterCapacities capacities{};
        for (int n = 1; n <= kMaxClusterSize; ++n) {
            capacities[n] = query_cluster_capacity(n);
        }
        it = state.by_device.emplace(device, capacities).first;
    }
    return it->second;
}

int cluster_capacity(int size) {
    return size >= 1 && size <= kMaxClusterSize ? cluster_capacities()[size] : 0;
}

constexpr std::uint32_t kRowsPrefillMinLong = 256;
constexpr std::uint32_t kRowsPrefillMinSwa = 512;
constexpr std::uint32_t kRowsMtpMin = 160;
constexpr std::uint32_t kRowsMtpR4 = 320;
constexpr std::uint32_t kRowsMtpWide = 640;
constexpr std::uint32_t kRowsVerifyMinTp8 = 320;
constexpr std::uint32_t kRowsWaveCtas = 128;
constexpr std::uint32_t kSwapMrMtpMinRows = 140;     // B >= 28 for 5-row draft blocks
constexpr std::uint32_t kSwapMrVerifySwaMinRows = 133;  // T > 132 (B >= 27 for 5-row SWA verify)
constexpr std::uint32_t kSwapMrVerifyLongMinRows = 60;  // B >= 12 for 5-row compressed verify
constexpr std::uint32_t kSwapMrLongMinReqs = 12;

constexpr std::uint32_t effective_rows_per_req(std::uint32_t rows_per_req) {
    return (rows_per_req >= 2u) ? rows_per_req : 5u;
}

constexpr int effective_swap_mr_rows(std::uint32_t rows_per_req) {
    const std::uint32_t r = effective_rows_per_req(rows_per_req);
    const std::uint32_t clamped = (r > 5u) ? 5u : r;
    return static_cast<int>(clamped <= 3u ? 3u : clamped);
}

bool swap_mr_swa_plan(const SparseMlaKey& shape, std::uint32_t sms, SparseMlaPlan& plan) {
    const bool is_mtp = shape.mode == SparseMlaMode::mtp;
    const bool is_verify = shape.mode == SparseMlaMode::verify;
    if ((!is_mtp && !is_verify) || shape.long_kv != SparseMlaLongKv::none) {
        return false;
    }
    const std::uint32_t min_rows = is_mtp ? kSwapMrMtpMinRows : kSwapMrVerifySwaMinRows;
    // When rows <= sms, 1-wave SwapS16 is preferred over SwapMr for all r in {2..5}.
    if (shape.rows < min_rows) return false;
    const std::uint32_t eff_sms = std::max<std::uint32_t>(sms, 1u);
    const std::uint32_t r_req = effective_rows_per_req(shape.rows_per_req);
    // SwapMr templates only support up to 5 rows per request; larger spans must use splittable plans.
    if (r_req > 5u) return false;
    const std::uint32_t reqs = (shape.rows + r_req - 1u) / r_req;

    // Verify SWA dispatch envelope:
    // On TP4 with r <= 4 (DSpark-1/2/3), RowsS16(r=4) packs 1 req/CTA with 4 warpgroups
    // and is preferred over SwapMr for all B > eff_sms/2 (also avoiding SwapMr's
    // head_groups 2<->1 wave-quantization cliffs).
    // For r == 5 on SWA-only layers (no Long KV), RowsS16(r=5/r=4) is preferred over SwapMr
    // at B in (eff_sms/2, 3*eff_sms/2], while 1-CTA/req SwapMr SWA is preferred above 3*eff_sms/2.
    if (is_verify && shape.tp == 4 &&
        ((r_req <= 4u && reqs > eff_sms / 2u) ||
         (r_req >= 5u && reqs > eff_sms / 2u && reqs <= (3u * eff_sms) / 2u))) {
        return false;
    }

    plan = SparseMlaPlan{};
    plan.family = SparseMlaFamily::swap_mr;
    plan.domain = SparseMlaDomain::fp16;
    plan.codec = SparseMlaCodec::b1;
    plan.gather = SparseMlaGather::cp_async;
    plan.tp = shape.tp;
    plan.rows_per_cta = effective_swap_mr_rows(shape.rows_per_req);
    plan.splits = 1;
    plan.reduce = SparseMlaReduce::none;
    plan.stages = 0;  // DirectSwa
    plan.decoders = 2;
    if (shape.tp == 8) {
        plan.head_groups = 1;
    } else {
        // TP4: switch between 2-CTA/req (n0, head_groups=2) and 1-CTA/req (h1, head_groups=1)
        // by wave count (h1 has a higher per-CTA cost than n0, so it is chosen when 7*ceil(B/sms) < 4*ceil(2B/sms)).
        const std::uint32_t waves_h1 = (reqs + eff_sms - 1u) / eff_sms;
        const std::uint32_t waves_n0 = (2u * reqs + eff_sms - 1u) / eff_sms;
        plan.head_groups = (7u * waves_h1 < 4u * waves_n0) ? 1 : 2;
    }
    return sparse_mla_supported(plan, shape.mode, shape.long_kv);
}

bool swap_mr_long_plan(const SparseMlaKey& shape, const SparseMlaClusterCapacities& capacities, SparseMlaPlan& plan) {
    if (shape.mode != SparseMlaMode::verify || shape.long_kv == SparseMlaLongKv::none) {
        return false;
    }
    const std::uint32_t sms = std::max<std::uint32_t>(capacities[1], 1u);
    const std::uint32_t r_req = effective_rows_per_req(shape.rows_per_req);
    // SwapMrLong templates use a 5-bit row mask and only support up to 5 rows per request.
    if (r_req > 5u) return false;
    const std::uint32_t reqs = (shape.rows + r_req - 1u) / r_req;

    // Verify C1/C2 dispatch envelope:
    // - TP4: other families cover all B=1..512 and top-k overlap regimes.
    //   * rows <= eff_sms: 1-wave SwapS16.
    //   * r <= 4: RowsS16(r=2) below eff_sms/2 requests, RowsS16(r=4) above.
    //   * r == 5: RowsS16(r=2) below eff_sms/3 requests, 2-wave SwapS16(s=1) just above,
    //     RowsS16(r=4) over the rest of the long-KV range, RowsS16(r=5) for short context
    //     or full long-KV near eff_sms, and uncapped RowsS16(r=4) above.
    // - TP8 (all r in {3, 4, 5}): SwapMrLong (cluster for B<=64, h1 for B>=65) is preferred
    //   over RowsS16(r=8) for B >= 12.
    if (shape.tp == 4) {
        return false;
    } else {
        if (r_req == 5u) {
            if (shape.rows < kSwapMrVerifyLongMinRows) return false;
        } else if (reqs < kSwapMrLongMinReqs) {
            return false;
        }
    }

    plan = SparseMlaPlan{};
    plan.family = SparseMlaFamily::swap_mr;
    plan.domain = SparseMlaDomain::fp16;
    plan.codec = SparseMlaCodec::b1;
    plan.gather = SparseMlaGather::cp_async;
    plan.tp = shape.tp;
    plan.rows_per_cta = effective_swap_mr_rows(shape.rows_per_req);
    plan.stages = 2;  // SwapMrLong
    plan.decoders = 2;

    // Pick largest cluster split that fits all (request, head_group) clusters in one wave.
    const std::uint32_t groups_for_split = (shape.tp == 4) ? 2u : 1u;
    constexpr int kSplitCandidates[] = {10, 8, 6, 5, 4, 3, 2};
    for (int s : kSplitCandidates) {
        const std::uint32_t cap = static_cast<std::uint32_t>(capacities[s]);
        if (cap > 0 && reqs * groups_for_split <= cap) {
            plan.splits = s;
            plan.head_groups = static_cast<int>(groups_for_split);
            plan.reduce = SparseMlaReduce::cluster;
            return sparse_mla_supported(plan, shape.mode, shape.long_kv);
        }
    }

    // Single-split SwapMrLong: on TP4 choose 3-WG h1 (1 CTA/req, 2 math + 1 dec) when it saves waves.
    plan.splits = 1;
    plan.reduce = SparseMlaReduce::none;
    if (shape.tp == 8) {
        plan.head_groups = 1;
    } else {
        const std::uint32_t waves_h1 = (reqs + sms - 1u) / sms;
        const std::uint32_t waves_n0 = (2u * reqs + sms - 1u) / sms;
        plan.head_groups = (waves_h1 < waves_n0) ? 1 : 2;
    }
    return sparse_mla_supported(plan, shape.mode, shape.long_kv);
}

bool rows_plan(const SparseMlaKey& shape, std::uint32_t sms, SparseMlaPlan& plan) {
    int r = 64 / sparse_mla_heads(shape.tp);
    const std::uint32_t eff_sms = std::max<std::uint32_t>(sms, 1u);
    if (shape.mode == SparseMlaMode::prefill) {
        const std::uint32_t min_rows =
            shape.long_kv == SparseMlaLongKv::none ? kRowsPrefillMinSwa : kRowsPrefillMinLong;
        if (shape.rows < min_rows) return false;
        while (r > 1 && (shape.rows + r - 1) / r < kRowsWaveCtas) r /= 2;
    } else if (shape.mode == SparseMlaMode::mtp) {
        if (shape.rows < kRowsMtpMin) return false;
        if (shape.rows < kRowsMtpR4) r = 2;
        else if (shape.rows < kRowsMtpWide) r = std::min(r, 4);
    } else if (shape.mode == SparseMlaMode::verify) {
        const std::uint32_t r_req = effective_rows_per_req(shape.rows_per_req);
        const std::uint32_t reqs = (shape.rows + r_req - 1u) / r_req;
        if (shape.long_kv != SparseMlaLongKv::none) {
            if (shape.tp == 4 && shape.rows > eff_sms) {
                if (r_req == 2u) {
                    // K=1 (block_size=2): every request has <= 2 rows, so RowsS16<16,2> uses the
                    // exact same 1 CTA/req as RowsS16<16,4> without wasting 50% of M=64 WGMMA!
                    r = 2;
                } else if (r_req <= 4u) {
                    if (shape.rows <= 2u * eff_sms) {
                        // Up to 2 waves of SwapS16(s=1) avoids RowsS16(r=2) top-k union bloat.
                        return false;
                    }
                    r = std::min(r, 4);
                } else if (r_req >= 5u) {
                    // Up to 3 waves of SwapS16(s=1) (T <= 396, covering B <= 64 for K=4 and K=5)
                    // avoids RowsS16 top-k union bloat across speculative verify rows.
                    if (r_req <= 6u && shape.rows <= 3u * eff_sms) {
                        return false;
                    }
                    const std::uint32_t waves_r5 = (reqs + eff_sms - 1u) / eff_sms;
                    const std::uint32_t waves_r4 = (2u * reqs + eff_sms - 1u) / eff_sms;
                    r = (r_req == 5u && waves_r5 == 1u && waves_r4 >= 2u) ? 5 : std::min(r, 4);
                } else {
                    return false;
                }
            } else {
                return false;
            }
        } else if (shape.tp == 4 && shape.rows >= kSwapMrVerifySwaMinRows &&
                   (r_req >= 6u ||
                    (r_req <= 4u && reqs > eff_sms / 2u) ||
                    (r_req == 5u && reqs > eff_sms / 2u && reqs <= (3u * eff_sms) / 2u))) {
            if (r_req == 5u) {
                const std::uint32_t waves_r5 = (reqs + eff_sms - 1u) / eff_sms;
                const std::uint32_t waves_r4 = (2u * reqs + eff_sms - 1u) / eff_sms;
                r = (waves_r5 == 1u && waves_r4 >= 2u) ? 5 : std::min(r, 4);
            } else if (r_req == 2u) {
                r = 2;
            } else {
                r = std::min(r, 4);
            }
        } else if (shape.tp != 8 || shape.rows < kRowsVerifyMinTp8) {
            return false;
        }
    } else {
        return false;
    }
    plan = SparseMlaPlan{};
    const bool prefill_fp8_qk = (shape.mode == SparseMlaMode::prefill) &&
                                (shape.ctx_form == SparseMlaCtxForm::bf16_raw) &&
                                (r != 5) && use_prefill_fp8_qk();
    const auto bm64_env = prefill_bm64_env();
    const std::uint32_t prefill_ctas =
        (shape.rows + static_cast<std::uint32_t>(r) - 1u) / static_cast<std::uint32_t>(r);
    const bool bm64_auto_eligible =
        (shape.long_kv == SparseMlaLongKv::none) || (prefill_ctas * 2u >= eff_sms);
    const bool use_prefill_bm64 =
        (shape.mode == SparseMlaMode::prefill) &&
        (shape.ctx_form == SparseMlaCtxForm::bf16_raw) &&
        !prefill_fp8_qk &&
        prefill_bm64_supported(sparse_mla_heads(shape.tp), r) &&
        (bm64_env == PrefillBm64Env::on ||
         (bm64_env == PrefillBm64Env::auto_mode && bm64_auto_eligible));
    plan.family = use_prefill_bm64 ? SparseMlaFamily::prefill_bm64 : SparseMlaFamily::rows_s16;
    plan.domain = prefill_fp8_qk ? SparseMlaDomain::fp8_qk : SparseMlaDomain::fp16;
    plan.codec = SparseMlaCodec::b1;
    plan.tp = shape.tp;
    plan.rows_per_cta = r;
    return true;
}

struct SplitChoice {
    int splits;
    int head_groups;
};

constexpr SplitChoice kCompressedTp4[] = {{10, 2}, {5, 2}, {10, 1}, {5, 1}, {4, 1}, {3, 1}, {2, 1}};
constexpr SplitChoice kCompressedTp4Mtp[] = {{6, 2}, {6, 1}, {4, 1}, {3, 1}, {2, 1}};
constexpr SplitChoice kCompressedTp8[] = {{10, 1}, {5, 1}, {4, 1}, {3, 1}, {2, 1}};
constexpr SplitChoice kCompressedTp8Mtp[] = {{6, 1}, {4, 1}, {3, 1}, {2, 1}};
constexpr SplitChoice kSwaTp4[] = {{2, 2}, {1, 2}};
constexpr SplitChoice kSwaTp4Mtp[] = {{3, 2}, {4, 1}, {2, 2}, {1, 2}};
constexpr SplitChoice kSwaTp8[] = {{4, 1}, {2, 1}};
constexpr SplitChoice kSwaTp8Mtp[] = {{3, 1}, {2, 1}};

constexpr std::uint32_t half_topk_visible(SparseMlaLongKv long_kv) {
    const auto compression = long_kv == SparseMlaLongKv::c2 ? model::Compression::c2 : model::Compression::c1;
    return static_cast<int>(compression) * (kSparseMlaTopK / 2);
}

SparseMlaPlan select_impl(const SparseMlaKey& shape, std::uint32_t heavy,
                          const SparseMlaClusterCapacities& capacities) {
    SparseMlaPlan plan{};
    auto unsplit_rd = [&] {
        plan = SparseMlaPlan{};
        plan.family = SparseMlaFamily::swap_rd;
        plan.domain = SparseMlaDomain::fp16;
        plan.codec = SparseMlaCodec::b1;
        plan.gather = SparseMlaGather::cp_async;
        plan.tp = shape.tp;
        plan.decoders = 2;
        plan.tile_groups = 2;
        return plan;
    };
    if (swap_mr_swa_plan(shape, static_cast<std::uint32_t>(capacities[1]), plan)) {
        return DEEPSEEK_V41_SPARSE_MLA_DISPATCH_ROWS ? plan : unsplit_rd();
    }
#if !defined(KEEL_DEEPSEEK_V41_DISABLE_VERIFY_SWAP_MR)
    if (swap_mr_long_plan(shape, capacities, plan)) {
        return DEEPSEEK_V41_SPARSE_MLA_DISPATCH_ROWS ? plan : unsplit_rd();
    }
#endif
    if (rows_plan(shape, static_cast<std::uint32_t>(capacities[1]), plan))
        return DEEPSEEK_V41_SPARSE_MLA_DISPATCH_ROWS ? plan : unsplit_rd();
    if (!DEEPSEEK_V41_SPARSE_MLA_DISPATCH_S16_SPLIT) return unsplit_rd();
    plan.family = SparseMlaFamily::swap_s16;
    plan.domain = SparseMlaDomain::fp16;
    plan.codec = SparseMlaCodec::b1;
    plan.gather = SparseMlaGather::cp_async;
    plan.tp = shape.tp;
    plan.decoders = 2;
    const bool compressed = shape.long_kv != SparseMlaLongKv::none;
    const bool mtp = shape.mode == SparseMlaMode::mtp;
    const auto sms = static_cast<std::uint32_t>(capacities[1]);
    auto fits = [&](int split, int groups) {
        const std::uint32_t g = static_cast<std::uint32_t>(groups);
        if (split == 1) return shape.rows * g <= sms;
        const auto capacity = static_cast<std::uint32_t>(capacities[split]);
        if (capacity == 0) return false;
        if (split == 2) return heavy * g <= capacity && shape.rows * g <= 2 * capacity;
        return shape.rows * g <= capacity;
    };
    constexpr int kLongTiles = kSparseMlaTopK / 64;
    auto take = [&](int split, int groups, SparseMlaReduce reduce) {
        plan.splits = split;
        plan.head_groups = groups;
        plan.reduce = reduce;
        plan.swa_last = compressed && kLongTiles % split != 0;
        plan.fused_tail = true;
        return plan;
    };
    const SplitChoice* list;
    std::size_t count;
    if (compressed) {
        if (shape.tp == 4) {
            list = mtp ? kCompressedTp4Mtp : kCompressedTp4;
            count = mtp ? std::size(kCompressedTp4Mtp) : std::size(kCompressedTp4);
        } else {
            list = mtp ? kCompressedTp8Mtp : kCompressedTp8;
            count = mtp ? std::size(kCompressedTp8Mtp) : std::size(kCompressedTp8);
        }
    } else if (shape.tp == 4) {
        list = mtp ? kSwaTp4Mtp : kSwaTp4;
        count = mtp ? std::size(kSwaTp4Mtp) : std::size(kSwaTp4);
    } else {
        list = mtp ? kSwaTp8Mtp : kSwaTp8;
        count = mtp ? std::size(kSwaTp8Mtp) : std::size(kSwaTp8);
    }
    int chosen = 1;
    std::size_t position = count;
    for (std::size_t i = 0; i < count; ++i) {
        if (!fits(list[i].splits, list[i].head_groups)) continue;
        if (list[i].splits == 1) return take(1, list[i].head_groups, SparseMlaReduce::last_cta);
        chosen = list[i].splits;
        position = i;
        break;
    }
    if (shape.tp == 8 && position > 0 && chosen <= 3) {
        for (int split = 4; split > chosen && split >= 3; --split) {
            if (shape.rows * static_cast<std::uint32_t>(split) <= sms) return take(split, 1, SparseMlaReduce::last_cta);
        }
    }
    if (chosen > 1) return take(chosen, list[position].head_groups, SparseMlaReduce::cluster);
    return take(1, 1, SparseMlaReduce::last_cta);
}

}  // namespace

SparseMlaPlan select_sparse_mla_plan(const SparseMlaShape& shape) {
    return select_sparse_mla_plan(shape, cluster_capacities());
}

SparseMlaPlan select_sparse_mla_plan(const SparseMlaShape& shape,
                                     const SparseMlaClusterCapacities& capacities) {
    const auto heavy = shape.long_kv != SparseMlaLongKv::none && shape.long_rows != 0
                           ? std::min(shape.long_rows, shape.rows)
                           : shape.rows;
    return select_impl({shape.mode, shape.long_kv, shape.tp, shape.rows}, heavy, capacities);
}

std::optional<SparseMlaPlan> select_sparse_mla_cap_plan(const SparseMlaKey& shape) {
    if ((shape.tp != 4 && shape.tp != 8) || shape.rows == 0 || shape.rows > kSparseMlaMaxRows ||
        shape.max_visible == 0 || shape.mode > SparseMlaMode::prefill || shape.long_kv > SparseMlaLongKv::c2 ||
        shape.ctx_form > SparseMlaCtxForm::bf16_raw)
        return std::nullopt;
    const auto heavy = shape.long_kv != SparseMlaLongKv::none && shape.max_visible < half_topk_visible(shape.long_kv)
                           ? 0u
                           : shape.rows;
    auto plan = select_impl(shape, heavy, cluster_capacities());
    plan.ctx_form = shape.ctx_form;
    return plan;
}

std::vector<std::uint32_t> sparse_mla_row_breakpoints(const SparseMlaKey& key_without_rows) {
    auto shape = key_without_rows;
    if ((shape.tp != 4 && shape.tp != 8) || shape.max_visible == 0 || shape.mode > SparseMlaMode::prefill ||
        shape.long_kv > SparseMlaLongKv::c2 || shape.ctx_form > SparseMlaCtxForm::bf16_raw) {
        return {};
    }
    const auto capacities = cluster_capacities();
    const bool is_short = shape.long_kv != SparseMlaLongKv::none &&
                          shape.max_visible < half_topk_visible(shape.long_kv);
    std::vector<std::uint32_t> points;
    std::optional<SparseMlaPlan> previous;
    for (shape.rows = 1; shape.rows <= kSparseMlaMaxRows; ++shape.rows) {
        const auto heavy = is_short ? 0u : shape.rows;
        auto plan = select_impl(shape, heavy, capacities);
        plan.ctx_form = shape.ctx_form;
        if (!previous.has_value() || plan != *previous) points.push_back(shape.rows);
        previous = plan;
    }
    return points;
}

std::vector<std::uint32_t> sparse_mla_context_breakpoints(const SparseMlaKey& key_without_context) {
    auto shape = key_without_context;
    std::vector<std::uint32_t> points{1};
    constexpr std::uint32_t kFullLongVisible = 1024u;
    if (shape.rows == 0) {
        shape.rows = 1;
        shape.max_visible = 1;
        if (!select_sparse_mla_cap_plan(shape)) return {};
        if (shape.long_kv != SparseMlaLongKv::none) {
            const auto capacities = cluster_capacities();
            const std::uint32_t thresholds[] = {half_topk_visible(shape.long_kv), kFullLongVisible};
            for (std::uint32_t th : thresholds) {
                if (th <= points.back()) continue;
                for (std::uint32_t r = 1; r <= kSparseMlaMaxRows; ++r) {
                    shape.rows = r;
                    shape.max_visible = th - 1u;
                    const auto low_h = shape.max_visible < half_topk_visible(shape.long_kv) ? 0u : r;
                    auto low = select_impl(shape, low_h, capacities);
                    shape.max_visible = th;
                    const auto high_h = shape.max_visible < half_topk_visible(shape.long_kv) ? 0u : r;
                    auto high = select_impl(shape, high_h, capacities);
                    if (low != high) {
                        points.push_back(th);
                        break;
                    }
                }
            }
        }
        return points;
    }
    shape.max_visible = 1;
    auto prev = select_sparse_mla_cap_plan(shape);
    if (!prev) return {};
    if (shape.long_kv != SparseMlaLongKv::none) {
        const std::uint32_t thresholds[] = {half_topk_visible(shape.long_kv), kFullLongVisible};
        for (std::uint32_t th : thresholds) {
            if (th <= points.back()) continue;
            shape.max_visible = th;
            const auto cur = select_sparse_mla_cap_plan(shape);
            if (cur && cur != prev) {
                points.push_back(th);
                prev = cur;
            }
        }
    }
    return points;
}

bool sparse_mla_cluster_capacities_cached(int device) {
    auto& state = cluster_capacity_cache();
    const std::lock_guard lock(state.mutex);
    return state.by_device.find(device) != state.by_device.end();
}

}  // namespace deepseek_v41::kernels::sm90a
