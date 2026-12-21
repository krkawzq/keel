#pragma once

#include "sparse_mla_producer.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

// Swap-AB SWA: 64 keys in M, eight contiguous heads of each row in N.
// Every CTA owns one request and one head group (or both 8-head groups on TP4
// when DirectMtp && MathGroups == 2, running 3 warpgroups: 2 MMA @ 216 regs +
// 1 Decoder @ 72 regs). Two decoded tiles let the decoder advance while the
// MMA warpgroup consumes the preceding tile.
template <int Rows, int HeadGroups, SparseMlaReduce Reduce, bool DirectMtp = false, int MathGroups = 1>
struct SwapMr {
    static constexpr int kHeads = 8;
    static constexpr int kCtxHeads = HeadGroups * kHeads;
    static constexpr int N = Rows * kHeads;
    static constexpr int J = Rows;
    static constexpr int kMathThreads = MathGroups * kWarpgroup;
    static constexpr int kDecoderWgs = DirectMtp ? (3 - MathGroups) : 2;
    static constexpr int kDecoderThreads = kDecoderWgs * kWarpgroup;
    static constexpr int kProducerBase = kMathThreads + kDecoderThreads;
    static constexpr int kThreads = kProducerBase + (DirectMtp ? 0 : kWarpgroup);
    static constexpr bool kSharedMax = MathGroups == 2 || Rows >= 4;
    static constexpr int kTailThreads = kThreads;
    static constexpr int kTailBarrier = 2;
    static constexpr int kMmaBarrier = 1;
    static constexpr int kMmaRegisters = MathGroups == 2 ? 216 : DirectMtp ? 240 : 232;
    static constexpr int kOtherRegisters = MathGroups == 2 ? 72 : DirectMtp ? 128 : 88;
    static_assert(kMmaRegisters * MathGroups + kOtherRegisters * (kThreads / kWarpgroup - MathGroups) <=
                  (kThreads == 384 ? 3 * 168 : 4 * 128));
    static_assert(MathGroups == 1 || (DirectMtp && HeadGroups == 2));
    static_assert(!DirectMtp || (Rows >= 3 && Rows <= 5 && Reduce == SparseMlaReduce::last_cta));
    static_assert(Rows >= 3 && Rows <= 5);
    static_assert(HeadGroups == 1 || HeadGroups == 2);
    using Mma = mma::Wgmma<N, mma::Type::f16>;
    using Acc = mma::Acc<N>;
    using Tail = SplitTail<kHeads, HeadGroups, kTailThreads, kTailBarrier, Rows>;

    static constexpr int kTileBytes = kTileKeys * kDim * 2;
    static constexpr int kGroupStride = 36;
    static constexpr int kDecOffset = 0;
    static constexpr int kQOffset = 2 * kTileBytes;
    static constexpr int kQBytes = N * kDim * 2;
    static constexpr int kPBytes = N * 128;
    static constexpr int kPOffset = kQOffset + MathGroups * kQBytes;
    static constexpr int kPEnd = kPOffset + (DirectMtp ? MathGroups : 2) * kPBytes;
    static constexpr int kStageOffset = (kPEnd + 1023) / 1024 * 1024;
    static constexpr int kMaxOffset = DirectMtp ? kPEnd : kStageOffset + kStageBytes;
    static constexpr int kSumOffset = kMaxOffset + MathGroups * 4 * N * sizeof(float);
    static constexpr int kRopeOffset = kSumOffset + MathGroups * 4 * N * sizeof(float);
    static constexpr int kSinkOffset = kRopeOffset + Rows * kSparseMlaRopeDim * sizeof(float);
    static constexpr int kMlOffset = kSinkOffset + MathGroups * N * sizeof(float);
    static constexpr int kStatBytes = MathGroups * 2 * N * sizeof(float);
    static constexpr int kBarrierOffset = (kMlOffset + kStatBytes + 7) / 8 * 8;
    static constexpr int kFlagOffset = kBarrierOffset + 6 * sizeof(std::uint64_t);
    static constexpr int kSharedBytes =
        (DirectMtp ? kBarrierOffset + 4 * sizeof(std::uint64_t) : kFlagOffset + sizeof(std::uint32_t)) + 1023;
    static_assert(kSharedBytes <= 227 * 1024);
    static_assert(N * 16 * kGroupStride * sizeof(float) <= 2 * kTileBytes);

    __device__ __forceinline__ static mma::SharedDescriptor descriptor_addr(std::uint32_t smem_addr) {
        constexpr std::uint32_t kMask = 0x3ffffu;
        const std::uint64_t start = (smem_addr & kMask) >> 4;
        constexpr std::uint64_t kLeading = (16u & kMask) >> 4;
        constexpr std::uint64_t kStride = (1024u & kMask) >> 4;
        constexpr std::uint64_t kMode = static_cast<std::uint64_t>(wgmma::Swizzle::bytes_128);
        return {start | (kLeading << 16) | (kStride << 32) | (kMode << 62)};
    }

    __device__ __forceinline__ static float smem_ldf32(std::uint32_t addr) {
        float v;
        asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr));
        return v;
    }

    __device__ __forceinline__ static void smem_stf32(std::uint32_t addr, float v) {
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
    }

    __device__ __forceinline__ static void mbarrier_wait_hw(std::uint32_t barrier_addr, std::uint32_t parity) {
        asm volatile(
            "{\n"
            ".reg .pred done;\n"
            "wait_mr_hw:\n"
            "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, 10000000;\n"
            "@!done bra wait_mr_hw;\n"
            "}\n" :: "r"(barrier_addr), "r"(parity) : "memory");
    }

    __device__ __forceinline__ static void mbarrier_arrive_addr(std::uint32_t barrier_addr) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(barrier_addr) : "memory");
    }

    __device__ __forceinline__ static void stmatrix_x4_addr(std::uint32_t addr, unsigned a, unsigned b, unsigned c,
                                                            unsigned d) {
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(a),
                     "r"(b), "r"(c), "r"(d) : "memory");
    }

    __device__ __forceinline__ static void stmatrix_x2_addr(std::uint32_t addr, unsigned a, unsigned b) {
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [%0], {%1,%2};" :: "r"(addr), "r"(a), "r"(b)
                     : "memory");
    }

    __device__ __forceinline__ static RowPlan request_plan(const SparseMlaInputs& in, context::QuerySpan span,
                                                           std::uint32_t request, std::uint32_t split,
                                                           std::uint32_t splits) {
        auto keys = safe_swa_keys(in, in.mode, span.first_position, span, request);
        if (in.swa_current[request].ring.block.data != nullptr) {
            keys.current_end = span.first_position + span.row_count;
            if (keys.current_end < keys.current_begin) keys.current_end = keys.current_begin;
        }
        const auto tiles = (keys.count() + kTileKeys - 1) / kTileKeys;
        return {{request, span.first_position, span}, keys, keys.count(), 0,
                split * tiles / splits, (split + 1) * tiles / splits, 0, 0};
    }

    __device__ __forceinline__ static std::uint32_t key_position(SwaKeys keys, std::uint32_t index) {
        const auto history = keys.history_count();
        return index < history ? keys.history_begin + index : keys.current_begin + index - history;
    }

    __device__ __forceinline__ static void decode_unit(const std::uint8_t* stage, int key, int d8,
                                                       std::uint32_t tile_addr) {
        const uint2 raw = lds64(stage + key * kSwaStride + 8 * d8);
        const unsigned scale = ue8m0_f16x2(lds8(stage + kStageDataBytes + key * kScaleStride + d8 / 4));
        unsigned a[2], b[2];
        mxfp8_swa::decode_f16(raw.x, scale, a);
        mxfp8_swa::decode_f16(raw.y, scale, b);
        const std::uint32_t dst = tile_addr + static_cast<std::uint32_t>((d8 / 8) * 8192 + swizzle_chunk(key, d8 % 8));
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                     "r"(dst), "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]) : "memory");
    }

    __device__ __forceinline__ static void decode(std::uint32_t tiles, std::uint8_t* smem, std::uint32_t smem_base,
                                                  std::uint32_t raw_full_addr, std::uint32_t raw_empty_addr,
                                                  std::uint32_t dec_full_addr, std::uint32_t dec_empty_addr) {
        const int dt = threadIdx.x - kWarpgroup;
        for (std::uint32_t lt = 0; lt < tiles; ++lt) {
            const int buf = lt & 1;
            mbarrier_wait_hw(raw_full_addr, lt & 1);
            if (lt >= 2) mbarrier_wait_hw(dec_empty_addr + buf * 8u, ((lt >> 1) - 1) & 1);
            const std::uint32_t tile_addr = smem_base + kDecOffset + buf * kTileBytes;
            const auto* stage = smem + kStageOffset;
            #pragma unroll 4
            for (int u = dt; u < kTileKeys * kDim / 8; u += kDecoderThreads)
                decode_unit(stage, u >> 6, u & 63, tile_addr);
            fence_proxy_async_shared();
            mbarrier_arrive_addr(raw_empty_addr);
            mbarrier_arrive_addr(dec_full_addr + buf * 8u);
        }
    }

    // Direct SWA decode: 8 contiguous threads per key read 4 x 128B coalesced
    // cache lines and write swizzled 16-bit tiles with zero bank conflicts.
    __device__ __forceinline__ static void decode_direct(const SparseMlaInputs& in, RowPlan plan,
                                                         std::uint32_t smem_base, std::uint32_t full_addr,
                                                         std::uint32_t empty_addr) {
        constexpr int kKeysPerStep = kDecoderThreads / 8;  // 32 for n0, 16 for h1
        constexpr int kKeySteps = kTileKeys / kKeysPerStep;  // 2 for n0, 4 for h1
        const int dt = threadIdx.x - kMathThreads;
        const int k_lane = dt & 7;
        const int k_grp = dt >> 3;
        const int src_lane = (dt & 31) & ~7;
        const int swa_p_xor = k_lane >> 2;
        const int swa_col_base = (k_lane & 3) * 2;
        const auto history = in.swa_history[plan.bound.request].ring;
        const auto current = in.swa_current[plan.bound.request].ring;
        const std::uint32_t history_count = plan.swa.history_count();
        bool waited = false;
        for (std::uint32_t lt = 0; lt < plan.tiles(); ++lt) {
            const int buf = lt & 1;
            const auto info = plan.tile(lt);
            if (!waited && info.first + info.valid > history_count) {
                wait_prerequisite_grid();
                waited = true;
            }
            if (lt >= 2) mbarrier_wait_hw(empty_addr + buf * 8u, ((lt >> 1) - 1) & 1);
            const std::uint32_t tile_addr = smem_base + kDecOffset + buf * kTileBytes;
            #pragma unroll
            for (int ks = 0; ks < kKeySteps; ++ks) {
                const int key = ks * kKeysPerStep + k_grp;
                std::uintptr_t dptr = 0;
                std::uintptr_t sptr = 0;
                if (k_lane == 0 && static_cast<std::uint32_t>(key) < info.valid) {
                    const std::uint32_t index = info.first + key;
                    if (index < history_count) {
                        const auto record = history.row(history.layout.slot_for_position(plan.swa.history_begin + index));
                        dptr = reinterpret_cast<std::uintptr_t>(record.data);
                        sptr = reinterpret_cast<std::uintptr_t>(record.scales);
                    } else {
                        const auto record = current.row(current.layout.slot_for_position(
                            plan.swa.current_begin + index - history_count));
                        dptr = reinterpret_cast<std::uintptr_t>(record.data);
                        sptr = reinterpret_cast<std::uintptr_t>(record.scales);
                    }
                }
                dptr = __shfl_sync(0xffffffffu, dptr, src_lane);
                sptr = __shfl_sync(0xffffffffu, sptr, src_lane);
                const auto* data = reinterpret_cast<const std::uint8_t*>(dptr);
                const auto* scales = reinterpret_cast<const std::uint8_t*>(sptr);
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    uint4 raw{};
                    unsigned scale = 0;
                    if (data != nullptr) {
                        raw = __ldg(reinterpret_cast<const uint4*>(data + pass * 128 + k_lane * 16));
                        scale = ue8m0_f16x2(__ldg(scales + pass * 4 + (k_lane >> 1)));
                    }
                    const int chunk = pass * 2 + (k_lane >> 2);
                    const std::uint32_t dst_base = tile_addr + chunk * 8192u;
                    const unsigned w0 = swa_p_xor ? raw.z : raw.x;
                    const unsigned w1 = swa_p_xor ? raw.w : raw.y;
                    const unsigned w2 = swa_p_xor ? raw.x : raw.z;
                    const unsigned w3 = swa_p_xor ? raw.y : raw.w;
                    unsigned lo0[2], hi0[2], lo1[2], hi1[2];
                    mxfp8_swa::decode_f16(w0, scale, lo0);
                    mxfp8_swa::decode_f16(w1, scale, hi0);
                    mxfp8_swa::decode_f16(w2, scale, lo1);
                    mxfp8_swa::decode_f16(w3, scale, hi1);
                    const int col0 = swa_col_base + swa_p_xor;
                    const int col1 = swa_col_base + (1 ^ swa_p_xor);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                                 "r"(dst_base + swizzle_chunk(key, col0)), "r"(lo0[0]), "r"(lo0[1]), "r"(hi0[0]),
                                 "r"(hi0[1]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                                 "r"(dst_base + swizzle_chunk(key, col1)), "r"(lo1[0]), "r"(lo1[1]), "r"(hi1[0]),
                                 "r"(hi1[1]) : "memory");
                }
            }
            fence_proxy_async_shared();
            mbarrier_arrive_addr(full_addr + buf * 8u);
        }
        if (!waited) wait_prerequisite_grid();
    }

    __device__ __forceinline__ static void load_q(const SparseMlaInputs& in, context::QuerySpan span,
                                                  std::uint32_t q_smem_addr, int tid, int head_group) {
        constexpr int kChunksPerHead = kDim / 8;
        constexpr int kBatches = N * kChunksPerHead / kWarpgroup;
        #pragma unroll
        for (int i = 0; i < kBatches; ++i) {
            const int n = 2 * i + tid / kChunksPerHead;
            const int row = n / kHeads;
            const int head = head_group * kHeads + n % kHeads;
            const int d0 = (tid % kChunksPerHead) * 8;
            uint4 raw{};
            if (static_cast<std::uint32_t>(row) < span.row_count) {
                raw = __ldg(reinterpret_cast<const uint4*>(in.q.row(span.row_begin + row) + head * kDim + d0));
            }
            unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p)
                w[p] = pack_half2(__uint_as_float(w[p] << 16), __uint_as_float(w[p] & 0xffff0000u));
            const std::uint32_t dst = q_smem_addr + (d0 / 64) * N * 128 + swizzle_chunk(n, (d0 % 64) / 8);
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                         "r"(dst), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
        }
    }

    __device__ __forceinline__ static void stage_normalized(std::uint32_t staged_addr, std::uint32_t sum_addr,
                                                            std::uint32_t sink_addr, std::uint32_t final_m_addr,
                                                            const Acc (&o)[8], const float (&m)[J][2], int tid) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int t = lane & 3;
        float inv[J][2];
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const std::uint32_t n = static_cast<std::uint32_t>(8 * j + 2 * t + e);
                const float sum = ((smem_ldf32(sum_addr + n * 4u) + smem_ldf32(sum_addr + (N + n) * 4u)) +
                                   smem_ldf32(sum_addr + (2 * N + n) * 4u)) +
                                  smem_ldf32(sum_addr + (3 * N + n) * 4u);
                const float sink2 = smem_ldf32(sink_addr + n * 4u);
                const float m_fin = kSharedMax ? smem_ldf32(final_m_addr + n * 4u) : m[j][e];
                inv[j][e] = (m_fin == -INFINITY) ? 0.0f : __frcp_rn(sum + exp2f(sink2 - m_fin));
            }
        }
        const int qm = lane >> 3;
        const int rr = lane & 7;
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            unsigned packed[J][2];
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                packed[j][0] = pack_bf162(o[mt].v[4 * j] * inv[j][0], o[mt].v[4 * j + 1] * inv[j][1]);
                packed[j][1] = pack_bf162(o[mt].v[4 * j + 2] * inv[j][0], o[mt].v[4 * j + 3] * inv[j][1]);
            }
            const std::uint32_t slab = staged_addr + static_cast<std::uint32_t>(mt * N * 128);
            #pragma unroll
            for (int j = 0; j + 1 < J; j += 2) {
                const int n = 8 * (j + (qm >> 1)) + rr;
                stmatrix_x4_addr(slab + swizzle_chunk(n, 2 * warp + (qm & 1)), packed[j][0], packed[j][1],
                                 packed[j + 1][0], packed[j + 1][1]);
            }
            if constexpr (J % 2 == 1) {
                const int n = 8 * (J - 1) + rr;
                stmatrix_x2_addr(slab + swizzle_chunk(n, 2 * warp + (qm & 1)), packed[J - 1][0], packed[J - 1][1]);
            }
        }
    }

    __device__ __forceinline__ static void mma_loop(const KernelArguments& args, RowPlan plan,
                                                    std::uint32_t smem_base, std::uint32_t dec_full_addr,
                                                    std::uint32_t dec_empty_addr) {
        const auto& in = args.in;
        const auto span = plan.bound.span;
        const int tid = MathGroups > 1 ? static_cast<int>(threadIdx.x) & (kWarpgroup - 1)
                                       : static_cast<int>(threadIdx.x);
        const int math_group = MathGroups > 1 ? static_cast<int>(threadIdx.x) >> 7 : 0;
        const int head_group = MathGroups > 1 ? math_group : static_cast<int>(blockIdx.z);
        const int barrier = kMmaBarrier + math_group;
        const std::uint32_t q_smem_addr = smem_base + kQOffset + static_cast<std::uint32_t>(math_group * kQBytes);
        const std::uint32_t p_base_addr = smem_base + kPOffset + static_cast<std::uint32_t>(math_group * kPBytes);
        const std::uint32_t max_base = smem_base + kMaxOffset + static_cast<std::uint32_t>(math_group * 4 * N * 4);
        const std::uint32_t sum_base = smem_base + kSumOffset + static_cast<std::uint32_t>(math_group * 4 * N * 4);
        const std::uint32_t sink_base = smem_base + kSinkOffset + static_cast<std::uint32_t>(math_group * N * 4);
        const std::uint32_t ml_base = smem_base + kMlOffset + static_cast<std::uint32_t>(math_group * 2 * N * 4);

        for (int i = threadIdx.x; i < Rows * kSparseMlaRopeDim; i += kMathThreads) {
            const int row = i / kSparseMlaRopeDim;
            const float rv = static_cast<std::uint32_t>(row) < span.row_count
                                 ? in.rope.row(span.first_position + row)[i % kSparseMlaRopeDim]
                                 : 0.0f;
            smem_stf32(smem_base + kRopeOffset + static_cast<std::uint32_t>(i) * 4u, rv);
        }
        if (tid < N) {
            smem_stf32(sink_base + static_cast<std::uint32_t>(tid) * 4u,
                       in.sink[head_group * kHeads + tid % kHeads] * kLog2e);
            if constexpr (kSharedMax) smem_stf32(ml_base + static_cast<std::uint32_t>(tid) * 4u, -INFINITY);
        }

        wait_prerequisite_grid();
        allow_dependent_grid();
        const std::uint32_t tiles = plan.tiles();
        load_q(in, span, q_smem_addr, tid, head_group);
        fence_proxy_async_shared();
        named_barrier(barrier, kWarpgroup);

        Acc o[8];
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) o[mt].v[i] = 0.0f;
        }
        float m_run[J][2];
        float l_run[J][2];
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            if constexpr (!kSharedMax) m_run[j][0] = m_run[j][1] = -INFINITY;
            l_run[j][0] = l_run[j][1] = 0.0f;
        }
        const bool mtp = in.mode == SparseMlaMode::mtp;

        for (std::uint32_t lt = 0; lt < tiles; ++lt) {
            const int buf = lt & 1;
            const int parity = DirectMtp ? 0 : (lt & 1);
            const TileInfo tile = plan.tile(lt);
            mbarrier_wait_hw(dec_full_addr + buf * 8u, (lt >> 1) & 1);
            __syncwarp();

            Acc s;
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) s.v[i] = 0.0f;
            {
                const auto td = descriptor_addr(smem_base + kDecOffset + buf * kTileBytes);
                const auto qd = descriptor_addr(q_smem_addr);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 32; ++ks) {
                    const std::uint32_t offset = (ks / 4) * 8192 + (ks % 4) * 32;
                    Mma::template ss<wgmma::Accumulate::add>(advance(td, offset),
                                                             advance(qd, (ks / 4) * N * 128 + (ks % 4) * 32), s);
                }
                wgmma::commit_group();
                wgmma::wait_group<0>();
            }
            pin(s);

            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int t = lane & 3;
            const int r0 = 16 * warp + g;

            const std::uint32_t k0 = key_position(plan.swa, tile.first + r0);
            const std::uint32_t k1 = key_position(plan.swa, tile.first + r0 + 8);
            constexpr float scale2 = kSoftmaxScale * kLog2e;
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                const std::uint32_t query = span.first_position + j;
                const std::uint32_t lo = clamp_sub(query + 1, kSparseMlaWindow);
                const bool valid0 = static_cast<std::uint32_t>(r0) < tile.valid && (mtp || (k0 >= lo && k0 <= query));
                const bool valid1 =
                    static_cast<std::uint32_t>(r0 + 8) < tile.valid && (mtp || (k1 >= lo && k1 <= query));
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool valid = static_cast<std::uint32_t>(j) < span.row_count && (q < 2 ? valid0 : valid1);
                    s.v[4 * j + q] = valid ? s.v[4 * j + q] * scale2 : -INFINITY;
                }
            }
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float v = fmaxf(s.v[4 * j + e], s.v[4 * j + 2 + e]);
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
                    if (g == 0) smem_stf32(max_base + static_cast<std::uint32_t>(warp * N + 8 * j + 2 * t + e) * 4u, v);
                }
            }
            named_barrier(barrier, kWarpgroup);
            const std::uint32_t prev_m_addr = ml_base + static_cast<std::uint32_t>((lt & 1) * N * 4);
            const std::uint32_t next_m_addr = ml_base + static_cast<std::uint32_t>((1 - (lt & 1)) * N * 4);
            const std::uint32_t p_smem_addr = p_base_addr + static_cast<std::uint32_t>(parity * kPBytes);
            const int qm = lane >> 3;
            const int rr = lane & 7;
            unsigned p_prev0 = 0, p_prev1 = 0;
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                float m_use[2];
                float alpha[2];
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const std::uint32_t col = static_cast<std::uint32_t>(8 * j + 2 * t + e);
                    const float v = fmaxf(fmaxf(smem_ldf32(max_base + col * 4u), smem_ldf32(max_base + (N + col) * 4u)),
                                          fmaxf(smem_ldf32(max_base + (2 * N + col) * 4u),
                                                smem_ldf32(max_base + (3 * N + col) * 4u)));
                    const float m_prev = kSharedMax ? smem_ldf32(prev_m_addr + col * 4u) : m_run[j][e];
                    const float m_new = fmaxf(m_prev, v);
                    m_use[e] = m_new == -INFINITY ? 0.0f : m_new;
                    alpha[e] = exp2f(m_prev - m_use[e]);
                    if constexpr (kSharedMax) {
                        if (warp == 0 && g == 0) smem_stf32(next_m_addr + col * 4u, m_new);
                    } else {
                        m_run[j][e] = m_new;
                    }
                }
                float p[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) p[q] = exp2f(s.v[4 * j + q] - m_use[q & 1]);
                #pragma unroll
                for (int e = 0; e < 2; ++e) l_run[j][e] = l_run[j][e] * alpha[e] + p[e] + p[2 + e];
                const unsigned cur0 = pack_half2(p[0], p[1]);
                const unsigned cur1 = pack_half2(p[2], p[3]);
                if ((j & 1) == 0) {
                    if (j + 1 == J) {
                        const int n = 8 * j + rr;
                        stmatrix_x2_addr(p_smem_addr + swizzle_chunk(n, 2 * warp + (qm & 1)), cur0, cur1);
                    } else {
                        p_prev0 = cur0;
                        p_prev1 = cur1;
                    }
                } else {
                    const int n = 8 * ((j - 1) + (qm >> 1)) + rr;
                    stmatrix_x4_addr(p_smem_addr + swizzle_chunk(n, 2 * warp + (qm & 1)), p_prev0, p_prev1, cur0, cur1);
                }
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) o[mt].v[4 * j + q] *= alpha[q & 1];
                }
            }
            fence_proxy_async_shared();
            named_barrier(barrier, kWarpgroup);

            {
                const auto td = descriptor_addr(smem_base + kDecOffset + buf * kTileBytes);
                const auto pd = descriptor_addr(p_smem_addr);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    #pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        Mma::template ss<wgmma::Accumulate::add, 1, 0>(advance(td, mt * 8192 + ks * 2048),
                                                                       advance(pd, 32 * ks), o[mt]);
                    }
                }
                wgmma::commit_group();
                wgmma::wait_group<0>();
            }
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) pin(o[mt]);
            mbarrier_arrive_addr(dec_empty_addr + buf * 8u);
        }

        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int t = lane & 3;
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = l_run[j][e];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                if (g == 0) smem_stf32(sum_base + static_cast<std::uint32_t>(warp * N + 8 * j + 2 * t + e) * 4u, v);
            }
        }
        named_barrier(barrier, kWarpgroup);

        const std::uint32_t final_m_addr = ml_base + static_cast<std::uint32_t>((tiles & 1) * N * 4);
        if constexpr (DirectMtp) {
            stage_normalized(q_smem_addr, sum_base, sink_base, final_m_addr, o, m_run, tid);
            return;
        }
        if constexpr (Reduce == SparseMlaReduce::last_cta) {
            if (args.splits == 1) {
                stage_normalized(smem_base + kDecOffset, sum_base, sink_base, final_m_addr, o, m_run, tid);
                return;
            }
        }
        float m_fin[J][2];
        if constexpr (kSharedMax) {
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const std::uint32_t col = static_cast<std::uint32_t>(8 * j + 2 * t + e);
                    m_fin[j][e] = smem_ldf32(final_m_addr + col * 4u);
                }
            }
            named_barrier(barrier, kWarpgroup);
        }
        const std::uint32_t stg_base = smem_base + kDecOffset;
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const std::uint32_t col = static_cast<std::uint32_t>(8 * j + 2 * t + e);
                if (warp == 0 && g == 0) {
                    const float mv = kSharedMax ? m_fin[j][e] : m_run[j][e];
                    const float lsum = ((smem_ldf32(sum_base + col * 4u) + smem_ldf32(sum_base + (N + col) * 4u)) +
                                        smem_ldf32(sum_base + (2 * N + col) * 4u)) +
                                       smem_ldf32(sum_base + (3 * N + col) * 4u);
                    smem_stf32(ml_base + col * 4u, mv);
                    smem_stf32(ml_base + (N + col) * 4u, lsum);
                }
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int d = 64 * mt + 16 * warp + g + 8 * h;
                        const std::uint32_t idx =
                            static_cast<std::uint32_t>((col * 16 + d / 32) * kGroupStride + d % 32);
                        smem_stf32(stg_base + idx * 4u, o[mt].v[4 * j + 2 * h + e]);
                    }
                }
            }
        }
    }

    __device__ __forceinline__ static void store_normalized(const KernelArguments& args, context::QuerySpan span,
                                                            std::uint32_t staged_addr, const float* rope) {
        constexpr int kGroups = N * (kDim / 32);
        for (int group = threadIdx.x; group < MathGroups * kGroups; group += kThreads) {
            const int math_group = MathGroups > 1 ? group / kGroups : 0;
            const int head_group = MathGroups > 1 ? math_group : static_cast<int>(blockIdx.z);
            const int local_group = group - math_group * kGroups;
            const int n = local_group / (kDim / 32);
            const int dim0 = (local_group % (kDim / 32)) * 32;

            const std::uint32_t slab =
                staged_addr + static_cast<std::uint32_t>(math_group * kQBytes + (dim0 / 64) * N * 128);
            float4 x[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint4 raw;
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                             : "r"(slab + swizzle_chunk(n, (dim0 % 64) / 8 + i)));
                x[2 * i] = make_float4(__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                                       __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u));
                x[2 * i + 1] = make_float4(__uint_as_float(raw.z << 16), __uint_as_float(raw.z & 0xffff0000u),
                                           __uint_as_float(raw.w << 16), __uint_as_float(raw.w & 0xffff0000u));
            }
            const int local_row = n / kHeads;
            store_ctx_chunks<HeadGroups * kHeads, 8, true>(
                args.out, span.row_begin + local_row, head_group * kHeads + n % kHeads,
                dim0, x, 0.0f, 1.0f, -INFINITY, rope + local_row * kSparseMlaRopeDim,
                static_cast<std::uint32_t>(local_row) < span.row_count);
        }
    }

    __device__ __forceinline__ static void finish(const KernelArguments& args, context::QuerySpan span,
                                                  std::uint8_t* smem, std::uint32_t smem_base) {
        cta_barrier();
        if constexpr (DirectMtp) {
            if constexpr (MathGroups > 1) {
                __syncwarp();
                set_max_registers_inc<128>();
            }
            store_normalized(args, span, smem_base + kQOffset, reinterpret_cast<const float*>(smem + kRopeOffset));
        } else {
            const typename Tail::State state{args, span.row_begin, blockIdx.y, args.splits,
                                             reinterpret_cast<const float*>(smem + kDecOffset),
                                             reinterpret_cast<const float*>(smem + kMlOffset),
                                             reinterpret_cast<const float*>(smem + kRopeOffset),
                                             reinterpret_cast<const float*>(smem + kSinkOffset),
                                             reinterpret_cast<std::uint32_t*>(smem + kFlagOffset), nullptr, span.row_count};
            if constexpr (Reduce == SparseMlaReduce::cluster) {
                __syncwarp();
                set_max_registers_inc<128>();
                cluster_arrive_release();
                cluster_wait_acquire();
                constexpr int kGroups = N * (kDim / 32);
                static_assert((kGroups + 1) / 2 <= kThreads);
                const int rank = cluster_rank();
                const int begin = rank * kGroups / args.splits;
                const int end = (rank + 1) * kGroups / args.splits;
                const int group = begin + threadIdx.x;
                if (group < end) {
                    const int n = group / (kDim / 32);
                    Tail::template merge_to_ctx<8, 3>(state, ClusterSource<N>{state.staging, state.ml}, args.splits, n,
                                                       (group % (kDim / 32)) * 32, true);
                }
                cluster_arrive_release();
                cluster_wait_acquire();
            } else if (args.splits == 1) {
                store_normalized(args, span, smem_base + kDecOffset, state.rope);
            } else if (threadIdx.x < kTailThreads) {
                Tail::template run<Reduce>(state);
            }
        }
    }

    __device__ static void run(const KernelArguments& args) {
        extern __shared__ unsigned char raw_shared[];
        auto* smem = reinterpret_cast<std::uint8_t*>(
            (reinterpret_cast<std::uintptr_t>(raw_shared) + 1023) & ~static_cast<std::uintptr_t>(1023));
        const std::uint32_t smem_base = shared_address(smem);
        const std::uint32_t raw_full_addr = smem_base + kBarrierOffset;
        const std::uint32_t raw_empty_addr = raw_full_addr + 8u;
        const std::uint32_t dec_full_addr = DirectMtp ? raw_full_addr : raw_empty_addr + 8u;
        const std::uint32_t dec_empty_addr = dec_full_addr + 16u;

        auto* raw_full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* raw_empty = raw_full + 1;
        auto* dec_full = DirectMtp ? raw_full : raw_empty + 1;
        auto* dec_empty = dec_full + 2;
        const auto& in = args.in;
        wait_prerequisite_grid();
        const auto rows = live_rows(in, args.cap);
        if (blockIdx.x >= live_requests(in)) return;
        const auto span = in.query_spans[blockIdx.x];
        if (span.row_count == 0 || span.row_count > Rows ||
            span.row_begin >= rows || span.row_count > rows - span.row_begin) {
            return;
        }
        const auto plan = request_plan(in, span, blockIdx.x, blockIdx.y, args.splits);
        if (plan.swa_count == 0u) {
            allow_dependent_grid();
            if (blockIdx.y == 0u) {
                const int head_begin = MathGroups > 1 ? 0 : static_cast<int>(blockIdx.z) * kHeads;
                const int head_count = MathGroups > 1 ? (HeadGroups * kHeads) : kHeads;
                zero_ctx_rows<HeadGroups * kHeads, kThreads>(
                    args.out, span.row_begin, span.row_count, head_begin, head_count, threadIdx.x);
            }
            return;
        }

        if (threadIdx.x == 0) {
            if constexpr (!DirectMtp) {
                mbarrier_init(raw_full, kWarpgroup);
                mbarrier_init(raw_empty, kDecoderThreads);
            }
            for (int s = 0; s < 2; ++s) {
                mbarrier_init(dec_full + s, kDecoderThreads);
                mbarrier_init(dec_empty + s, kMathThreads);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x < kMathThreads) {
            set_max_registers_inc<kMmaRegisters>();
            mma_loop(args, plan, smem_base, dec_full_addr, dec_empty_addr);
            set_max_registers_dec<kOtherRegisters>();
        } else {
            set_max_registers_dec<kOtherRegisters>();
            if constexpr (DirectMtp) {
                decode_direct(in, plan, smem_base, dec_full_addr, dec_empty_addr);
            } else if (threadIdx.x < kProducerBase) {
                wait_prerequisite_grid();
                decode(plan.tiles(), smem, smem_base, raw_full_addr, raw_empty_addr, dec_full_addr, dec_empty_addr);
            } else {
                gather_records<kProducerBase, 1, Load::cp_async>(in, plan, span.row_begin, blockIdx.y, args.splits,
                                                                smem + kStageOffset, nullptr, raw_full, raw_empty);
            }
        }
        finish(args, span, smem, smem_base);
    }
};

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
