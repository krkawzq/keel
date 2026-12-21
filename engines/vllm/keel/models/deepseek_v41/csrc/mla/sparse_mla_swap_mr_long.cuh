#pragma once

#include "sparse_mla_producer.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

// Multi-row Swap-AB for compressed (C1/C2) + SWA Verify: 64 keys in M,
// Rows * 8 contiguous heads in N (= 40).
// - MathGroups == 1 (n0): 3 WGs (384 threads): 1 MMA WG (240 regs) + 2 Decoder WGs (128 regs),
//   union in SMEM (0 workspace), supports cluster split-K.
// - MathGroups == 2 (h1, TP4 single-split): 4 WGs (512 threads): 2 MMA WGs (192 regs) +
//   2 Decoder WGs (64 regs), handles all 16 local heads in 1 CTA/request with 2x decoder
//   throughput (kKeySteps=2) and per-SM union in shared_scratch (flag_bytes == 0).
template <int Rows, int HeadGroups, SparseMlaReduce Reduce, int MathGroups = 1>
struct SwapMrLong {
    static constexpr int kHeads = 8;
    static constexpr int kCtxHeads = HeadGroups * kHeads;
    static constexpr int N = Rows * kHeads;
    static constexpr int J = Rows;
    static constexpr int kMathThreads = MathGroups * kWarpgroup;
    static constexpr int kDecoderWgs = 2;
    static constexpr int kDecoderThreads = kDecoderWgs * kWarpgroup;
    static constexpr int kThreads = (MathGroups + kDecoderWgs) * kWarpgroup;
    static constexpr bool kCluster = Reduce == SparseMlaReduce::cluster;
    static constexpr bool kUnionGlobal = MathGroups == 2;
    static constexpr int kMaxUnion = Rows * kSparseMlaTopK;
    static constexpr int kSmSlots = 256;

    static constexpr int kMmaBarrier = 1;
    static constexpr int kDecoderBarrier = 4;

    static constexpr int kMmaRegisters = MathGroups == 2 ? (Rows == 5 ? 208 : 192) : 240;
    static constexpr int kOtherRegisters = MathGroups == 2 ? (Rows == 5 ? 48 : 64) : 128;
    static constexpr int kFinishRegisters = 160;
    static_assert(kMmaRegisters * MathGroups + kOtherRegisters * kDecoderWgs <=
                  (MathGroups == 2 ? 4 * 128 : 3 * 168));
    static_assert(Rows >= 3 && Rows <= 5);
    static_assert(HeadGroups == 1 || HeadGroups == 2);
    static_assert(MathGroups == 1 || (MathGroups == 2 && HeadGroups == 2 && !kCluster));
    static_assert(Reduce == SparseMlaReduce::none || Reduce == SparseMlaReduce::cluster);

    using Mma = mma::Wgmma<N, mma::Type::f16>;
    using Acc = mma::Acc<N>;
    using LongDec = LongDecode<LongCodec::b1>;
    static constexpr float kLongFactor = static_cast<float>(1u << -LongDec::kExponent);

    static constexpr int kTileBytes = kTileKeys * kDim * 2;
    static constexpr int kGroupStride = 36;
    static constexpr int kDecOffset = 0;
    static constexpr int kQOffset = 2 * kTileBytes;
    static constexpr int kQBytes = N * kDim * 2;
    static constexpr int kPBytes = N * 128;
    static constexpr int kPOffset = kQOffset + MathGroups * kQBytes;
    static constexpr int kUnionOffset = kPOffset + MathGroups * kPBytes;
    static constexpr int kUnionBytes = kUnionGlobal ? 0 : kMaxUnion * sizeof(std::uint32_t);
    static constexpr int kMaxOffset = kUnionOffset + kUnionBytes;
    static constexpr int kSumOffset = kMaxOffset + MathGroups * 4 * N * sizeof(float);
    static constexpr int kRopeOffset = kSumOffset + MathGroups * 4 * N * sizeof(float);
    static constexpr int kSinkOffset = kRopeOffset + Rows * kSparseMlaRopeDim * sizeof(float);
    // Ping-pong running m[2][N] per math group during mma_loop, then reused for cluster (m, l)[2][N].
    static constexpr int kMlOffset = kSinkOffset + MathGroups * N * sizeof(float);
    static constexpr int kStatBytes = MathGroups * 2 * N * sizeof(float);
    static constexpr int kTileMaskOffset = (kMlOffset + kStatBytes + 15) / 16 * 16;
    static constexpr int kMetaOffset = kTileMaskOffset + 2 * kTileKeys;
    static constexpr int kBarrierOffset = (kMetaOffset + 16 + 7) / 8 * 8;
    static constexpr int kSharedBytes = kBarrierOffset + 5 * sizeof(std::uint64_t) + 1023;
    static_assert(kSharedBytes <= 227 * 1024, "SwapMrLong shared memory exceeds 227 KiB SMEM limit");
    static_assert(N * 16 * kGroupStride * sizeof(float) <= 2 * kTileBytes);

    static std::size_t workspace_bytes() {
        return kUnionGlobal ? static_cast<std::size_t>(kSmSlots) * kMaxUnion * sizeof(std::uint32_t) : 0u;
    }

    __device__ __forceinline__ static mma::SharedDescriptor descriptor_addr(std::uint32_t smem_addr) {
        constexpr std::uint32_t kMask = 0x3ffffu;
        const std::uint64_t start = (smem_addr & kMask) >> 4;
        constexpr std::uint64_t kLeading = (16u & kMask) >> 4;
        constexpr std::uint64_t kStride = (1024u & kMask) >> 4;
        constexpr std::uint64_t kMode = static_cast<std::uint64_t>(wgmma::Swizzle::bytes_128);
        return {start | (kLeading << 16) | (kStride << 32) | (kMode << 62)};
    }

    __device__ __forceinline__ static SwaKeys request_swa(const SparseMlaInputs& in, context::QuerySpan span,
                                                          std::uint32_t request) {
        auto keys = safe_swa_keys(in, in.mode, span.first_position, span, request);
        if (in.swa_current[request].ring.block.data != nullptr) {
            keys.current_end = span.first_position + span.row_count;
            if (keys.current_end < keys.current_begin) keys.current_end = keys.current_begin;
        }
        return keys;
    }

    __device__ __forceinline__ static std::uint32_t key_position(SwaKeys keys, std::uint32_t index) {
        const auto history = keys.history_count();
        return index < history ? keys.history_begin + index : keys.current_begin + index - history;
    }

    __device__ __forceinline__ static std::uint32_t* union_global_ptr(const KernelArguments& args) {
        if constexpr (!kUnionGlobal) {
            return nullptr;
        } else {
            unsigned smid;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
            if (smid >= kSmSlots) __trap();
            return reinterpret_cast<std::uint32_t*>(args.workspace) + static_cast<std::size_t>(smid) * kMaxUnion;
        }
    }

    __device__ __forceinline__ static std::uint32_t smem_ld32(std::uint32_t addr) {
        std::uint32_t v;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
        return v;
    }

    __device__ __forceinline__ static float smem_ldf32(std::uint32_t addr) {
        float v;
        asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr));
        return v;
    }

    __device__ __forceinline__ static std::uint32_t smem_ldu8(std::uint32_t addr) {
        std::uint32_t v;
        asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(addr));
        return v;
    }

    __device__ __forceinline__ static void smem_st32(std::uint32_t addr, std::uint32_t v) {
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(addr), "r"(v) : "memory");
    }

    __device__ __forceinline__ static void smem_stf32(std::uint32_t addr, float v) {
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
    }

    __device__ __forceinline__ static void smem_stu8(std::uint32_t addr, std::uint32_t v) {
        asm volatile("st.shared.u8 [%0], %1;" :: "r"(addr), "r"(v) : "memory");
    }

    __device__ __forceinline__ static void mbarrier_wait_hw(std::uint32_t barrier_addr, std::uint32_t parity) {
        asm volatile(
            "{\n"
            ".reg .pred done;\n"
            "wait_hw:\n"
            "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, 10000000;\n"
            "@!done bra wait_hw;\n"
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

    __device__ __forceinline__ static float fast_exp2(float x) {
        float r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        return r;
    }

    // Build a bitwise-deterministic owner-major union of the request's sorted
    // top-k lists: each entry packs (compressed_position << 5) | row_mask.
    __device__ __forceinline__ static std::uint32_t build_union(const SparseMlaInputs& in, context::QuerySpan span,
                                                                std::uint32_t smem_base, std::uint32_t* union_g,
                                                                int dt, std::uint32_t scratch_off = kDecOffset) {
        constexpr int kPerElem = kSparseMlaTopK / kDecoderThreads;  // 2 for n0, 4 for h1
        constexpr int kDecWarps = kDecoderThreads / 32;
        const int warp = dt >> 5;
        const int lane = dt & 31;
        const std::uint32_t R = span.row_count;
        const std::uint32_t union_smem_base = smem_base + kUnionOffset;

        auto write_union = [&](std::uint32_t idx, std::uint32_t packed) {
            if constexpr (!kUnionGlobal) smem_st32(union_smem_base + (idx << 2), packed);
            else union_g[idx] = packed;
        };

        if (R == 1) {
            const std::int32_t raw_cnt = static_cast<std::int32_t>(load_global(in.topk_counts + span.row_begin));
            const std::uint32_t cnt =
                raw_cnt > 0 ? min_u32(static_cast<std::uint32_t>(raw_cnt), kSparseMlaTopK) : 0u;
            const std::uint32_t* src = in.topk_positions.row(span.row_begin);
            #pragma unroll
            for (int p = 0; p < kPerElem; ++p) {
                const std::uint32_t i = static_cast<std::uint32_t>(dt + p * kDecoderThreads);
                if (i < cnt) write_union(i, (__ldg(src + i) << 5) | 1u);
            }
            if constexpr (kUnionGlobal) __threadfence_block();
            named_barrier(kDecoderBarrier, kDecoderThreads);
            return cnt;
        }

        const std::uint32_t lists_base = smem_base + scratch_off;
        const std::uint32_t scan_base = lists_base + Rows * kSparseMlaTopK * 4u;

        std::uint32_t cnt0 = 0;
        for (std::uint32_t r = 0; r < R; ++r) {
            const std::uint32_t row = span.row_begin + r;
            const std::int32_t raw_cnt = static_cast<std::int32_t>(load_global(in.topk_counts + row));
            const std::uint32_t cnt =
                raw_cnt > 0 ? min_u32(static_cast<std::uint32_t>(raw_cnt), kSparseMlaTopK) : 0u;
            if (r == 0) cnt0 = cnt;
            const std::uint32_t* src = in.topk_positions.row(row);
            const std::uint32_t rb = lists_base + r * kSparseMlaTopK * 4u;
            #pragma unroll
            for (int p = 0; p < kPerElem; ++p) {
                const std::uint32_t i = static_cast<std::uint32_t>(dt + p * kDecoderThreads);
                const std::uint32_t v = i < cnt ? __ldg(src + i) : 0xffffffffu;
                smem_st32(rb + (i << 2), v);
            }
        }
        named_barrier(kDecoderBarrier, kDecoderThreads);

        // Row 0 owns all its valid keys directly at union_out[0..cnt0).
        // Fast same-index short-circuit skips 9-step binary search when consecutive rows match.
        {
            std::uint32_t x[kPerElem];
            unsigned m[kPerElem];
            #pragma unroll
            for (int p = 0; p < kPerElem; ++p) {
                x[p] = smem_ld32(lists_base + (static_cast<std::uint32_t>(dt + p * kDecoderThreads) << 2));
                m[p] = 1u;
            }
            for (std::uint32_t k = 1; k < R; ++k) {
                const std::uint32_t ob = lists_base + k * kSparseMlaTopK * 4u;
                unsigned hit_bits = 0u;
                #pragma unroll
                for (int p = 0; p < kPerElem; ++p) {
                    const std::uint32_t i = static_cast<std::uint32_t>(dt + p * kDecoderThreads);
                    if (smem_ld32(ob + (i << 2)) == x[p]) {
                        m[p] |= (1u << k);
                        hit_bits |= (1u << p);
                    }
                }
                constexpr unsigned kAllHit = (1u << kPerElem) - 1u;
                if (!__all_sync(0xffffffffu, hit_bits == kAllHit)) {
                    #pragma unroll
                    for (int p = 0; p < kPerElem; ++p) {
                        if (((hit_bits >> p) & 1u) != 0u) continue;
                        std::uint32_t c = 0;
                        #pragma unroll
                        for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                            c += (smem_ld32(ob + ((c + step - 1) << 2)) < x[p]) ? step : 0;
                        }
                        if (smem_ld32(ob + (c << 2)) == x[p]) m[p] |= (1u << k);
                    }
                }
            }
            #pragma unroll
            for (int p = 0; p < kPerElem; ++p) {
                const std::uint32_t i = static_cast<std::uint32_t>(dt + p * kDecoderThreads);
                if (i < cnt0) write_union(i, (x[p] << 5) | m[p]);
            }
        }

        std::uint32_t total = cnt0;
        for (std::uint32_t r = 1; r < R; ++r) {
            const std::uint32_t mb = lists_base + r * kSparseMlaTopK * 4u;
            std::uint32_t x[kPerElem];
            unsigned m[kPerElem];
            unsigned drop_bits = 0u;
            #pragma unroll
            for (int p = 0; p < kPerElem; ++p) {
                x[p] = smem_ld32(mb + (static_cast<std::uint32_t>(dt + p * kDecoderThreads) << 2));
                m[p] = (1u << r);
                if (x[p] == 0xffffffffu) drop_bits |= (1u << p);
            }
            constexpr unsigned kAllDrop = (1u << kPerElem) - 1u;

            for (std::uint32_t k = 0; k < r; ++k) {
                if (__all_sync(0xffffffffu, drop_bits == kAllDrop)) break;
                const std::uint32_t ob = lists_base + k * kSparseMlaTopK * 4u;
                #pragma unroll
                for (int p = 0; p < kPerElem; ++p) {
                    const std::uint32_t i = static_cast<std::uint32_t>(dt + p * kDecoderThreads);
                    if (((drop_bits >> p) & 1u) == 0u && smem_ld32(ob + (i << 2)) == x[p]) {
                        drop_bits |= (1u << p);
                    }
                }
                if (__all_sync(0xffffffffu, drop_bits == kAllDrop)) break;
                #pragma unroll
                for (int p = 0; p < kPerElem; ++p) {
                    if (((drop_bits >> p) & 1u) != 0u) continue;
                    std::uint32_t c = 0;
                    #pragma unroll
                    for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                        c += (smem_ld32(ob + ((c + step - 1) << 2)) < x[p]) ? step : 0;
                    }
                    if (smem_ld32(ob + (c << 2)) == x[p]) {
                        drop_bits |= (1u << p);
                    }
                }
            }

            if (!__all_sync(0xffffffffu, drop_bits == kAllDrop)) {
                for (std::uint32_t k = r + 1; k < R; ++k) {
                    const std::uint32_t ob = lists_base + k * kSparseMlaTopK * 4u;
                    unsigned done_bits = drop_bits;
                    #pragma unroll
                    for (int p = 0; p < kPerElem; ++p) {
                        const std::uint32_t i = static_cast<std::uint32_t>(dt + p * kDecoderThreads);
                        if (((done_bits >> p) & 1u) == 0u && smem_ld32(ob + (i << 2)) == x[p]) {
                            m[p] |= (1u << k);
                            done_bits |= (1u << p);
                        }
                    }
                    if (!__all_sync(0xffffffffu, done_bits == kAllDrop)) {
                        #pragma unroll
                        for (int p = 0; p < kPerElem; ++p) {
                            if (((done_bits >> p) & 1u) != 0u) continue;
                            std::uint32_t c = 0;
                            #pragma unroll
                            for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                                c += (smem_ld32(ob + ((c + step - 1) << 2)) < x[p]) ? step : 0;
                            }
                            if (smem_ld32(ob + (c << 2)) == x[p]) {
                                m[p] |= (1u << k);
                            }
                        }
                    }
                }
            }

            const std::uint32_t mine = static_cast<std::uint32_t>(kPerElem - __popc(drop_bits));
            std::uint32_t incl = mine;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, incl, d);
                if (lane >= d) incl += v;
            }
            const std::uint32_t row_scan = scan_base + r * 32u;
            if (lane == 31) smem_st32(row_scan + (warp << 2), incl);
            named_barrier(kDecoderBarrier, kDecoderThreads);

            std::uint32_t base = 0;
            std::uint32_t row_total = 0;
            #pragma unroll
            for (int w = 0; w < kDecWarps; ++w) {
                const std::uint32_t c = smem_ld32(row_scan + (w << 2));
                if (w < warp) base += c;
                row_total += c;
            }
            std::uint32_t at = total + base + incl - mine;
            #pragma unroll
            for (int p = 0; p < kPerElem; ++p) {
                if (((drop_bits >> p) & 1u) == 0u) {
                    write_union(at++, (x[p] << 5) | m[p]);
                }
            }
            total += row_total;
        }

        if constexpr (kUnionGlobal) __threadfence_block();
        named_barrier(kDecoderBarrier, kDecoderThreads);
        return total;
    }

    __device__ __forceinline__ static void decode_loop(const KernelArguments& args, context::QuerySpan span,
                                                       SwaKeys swa, std::uint32_t request, std::uint32_t smem_base,
                                                       std::uint32_t dec_full_addr, std::uint32_t dec_empty_addr) {
        const auto& in = args.in;
        const int dt = threadIdx.x - kMathThreads;
        std::uint32_t* union_g = union_global_ptr(args);

        const std::uint32_t swa_count = swa.count();
        const std::uint32_t swa_tiles = (swa_count + kTileKeys - 1) / kTileKeys;
        const bool overlap_union = (!kCluster && args.splits == 1u && swa_tiles >= 2u);

        // 8 contiguous threads per key (128B cache-line coalesced loads, 0 excessive L2 sectors).
        constexpr int kKeysPerStep = kDecoderThreads / 8;  // 32 for both n0 and 4-WG h1
        constexpr int kKeySteps = kTileKeys / kKeysPerStep;  // 2
        const int k_lane = dt & 7;
        const int k_grp = dt >> 3;
        const int src_lane = (dt & 31) & ~7;

        auto decode_swa_tile = [&](std::uint32_t lt, std::uint32_t gt) {
            const auto history = in.swa_history[request].ring;
            const auto current = in.swa_current[request].ring;
            const std::uint32_t history_count = swa.history_count();
            const int swa_p_xor = k_lane >> 2;
            const int swa_col_base = (k_lane & 3) * 2;
            const int buf = lt & 1;
            const std::uint32_t first = gt * kTileKeys;
            const std::uint32_t valid = min_u32(kTileKeys, swa_count - first);
            if (lt >= 2) mbarrier_wait_hw(dec_empty_addr + buf * 8u, ((lt >> 1) - 1) & 1);
            const std::uint32_t tile_addr = smem_base + kDecOffset + buf * kTileBytes;

            #pragma unroll
            for (int ks = 0; ks < kKeySteps; ++ks) {
                const int key = ks * kKeysPerStep + k_grp;
                std::uintptr_t dptr = 0;
                std::uintptr_t sptr = 0;
                if (k_lane == 0 && static_cast<std::uint32_t>(key) < valid) {
                    const std::uint32_t index = first + key;
                    if (index < history_count) {
                        const auto record = history.row(history.layout.slot_for_position(swa.history_begin + index));
                        dptr = reinterpret_cast<std::uintptr_t>(record.data);
                        sptr = reinterpret_cast<std::uintptr_t>(record.scales);
                    } else {
                        const auto record = current.row(
                            current.layout.slot_for_position(swa.current_begin + index - history_count));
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
                    unsigned lo0[2], hi0[2];
                    mxfp8_swa::decode_f16(w0, scale, lo0);
                    mxfp8_swa::decode_f16(w1, scale, hi0);
                    const int col0 = swa_col_base + swa_p_xor;
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                                 "r"(dst_base + swizzle_chunk(key, col0)), "r"(lo0[0]), "r"(lo0[1]), "r"(hi0[0]),
                                 "r"(hi0[1]) : "memory");
                    mxfp8_swa::decode_f16(w2, scale, lo0);
                    mxfp8_swa::decode_f16(w3, scale, hi0);
                    const int col1 = swa_col_base + (1 ^ swa_p_xor);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                                 "r"(dst_base + swizzle_chunk(key, col1)), "r"(lo0[0]), "r"(lo0[1]), "r"(hi0[0]),
                                 "r"(hi0[1]) : "memory");
                }
            }
            fence_proxy_async_shared();
            mbarrier_arrive_addr(dec_full_addr + buf * 8u);
        };

        if (overlap_union) {
            decode_swa_tile(0u, 0u);
        }
        const std::uint32_t union_count =
            request_has_long_kv(in, request)
                ? build_union(in, span, smem_base, union_g, dt,
                              overlap_union ? (kDecOffset + kTileBytes) : kDecOffset)
                : 0u;
        if (dt == 0) smem_st32(smem_base + kMetaOffset, union_count);
        if (!overlap_union) cta_barrier();

        const std::uint32_t long_tiles = (union_count + kTileKeys - 1) / kTileKeys;
        const std::uint32_t total_tiles = swa_tiles + long_tiles;
        const std::uint32_t tile_begin = blockIdx.y * total_tiles / args.splits;
        const std::uint32_t tile_end = (blockIdx.y + 1) * total_tiles / args.splits;
        const std::uint32_t my_tiles = tile_end - tile_begin;
        const std::uint32_t swa_end_my = min_u32(tile_end, swa_tiles);
        const std::uint32_t swa_my = swa_end_my > tile_begin ? swa_end_my - tile_begin : 0u;
        const std::uint32_t long_my = my_tiles - swa_my;
        const std::uint32_t first_long_gt = tile_begin + swa_my;

        // 1. SWA (MXFP8) tiles: 8 threads load 4 x 128B contiguous cache lines per key.
        for (std::uint32_t lt = overlap_union ? 1u : 0u; lt < swa_my; ++lt) {
            decode_swa_tile(lt, tile_begin + lt);
        }

        // 2. Long-range (B1 NVFP4) tiles (separate scope keeps SWA state dead -> 0 spills in 48 regs!).
        if (long_my > 0) {
            const std::uint32_t* page_ids = in.pages.requests[request].page_ids;
            const std::uint32_t page_count = in.pages.requests[request].page_count;
            const std::uint32_t ratio = in.long_kv == SparseMlaLongKv::c2 ? 2u : 1u;
            const std::uint32_t rows_per_page = in.pages.tokens_per_page / ratio;
            const std::uint32_t rpp_mask = rows_per_page - 1u;
            const int rpp_shift = __ffs(rows_per_page) - 1;
            const bool rpp_pow2 = (rows_per_page & rpp_mask) == 0u;
            const std::uint32_t union_smem = smem_base + kUnionOffset;
            const std::uint32_t tile_masks_addr = smem_base + kTileMaskOffset;
            const int p_off = k_lane >> 1;
            const int half = k_lane & 1;

            auto fetch_one_key = [&](std::uint32_t first, std::uint32_t valid, int key, const std::uint8_t*& dp,
                                     const std::uint8_t*& sp, std::uint8_t& rmask) {
                std::uintptr_t dptr = 0;
                std::uintptr_t sptr = 0;
                rmask = 0;
                if (k_lane == 0 && static_cast<std::uint32_t>(key) < valid) {
                    const std::uint32_t entry =
                        kUnionGlobal ? __ldcg(union_g + first + key) : smem_ld32(union_smem + (first + key) * 4u);
                    const std::uint32_t pos = entry >> 5;
                    const std::uint32_t p_idx = rpp_pow2 ? (pos >> rpp_shift) : (pos / rows_per_page);
                    const std::uint32_t p_row = rpp_pow2 ? (pos & rpp_mask) : (pos % rows_per_page);
                    if (p_idx < page_count) {
                        const std::uint32_t page = __ldg(page_ids + p_idx);
                        if (page < in.latent.num_pages) {
                            rmask = static_cast<std::uint8_t>(entry & 31u);
                            const auto record = in.latent.page(page).row(p_row);
                            dptr = reinterpret_cast<std::uintptr_t>(record.data);
                            sptr = reinterpret_cast<std::uintptr_t>(record.scales);
                        }
                    }
                }
                dptr = __shfl_sync(0xffffffffu, dptr, src_lane);
                sptr = __shfl_sync(0xffffffffu, sptr, src_lane);
                dp = reinterpret_cast<const std::uint8_t*>(dptr);
                sp = reinterpret_cast<const std::uint8_t*>(sptr);
            };

            auto decode_one_pass = [&](std::uint32_t tile_addr, int key, int pass, uint4 r, unsigned sc) {
                const unsigned pair = nvfp4_kv::codec::scale_pair_f16(sc);
                const unsigned lo_s = nvfp4_kv::codec::low_half2(pair);
                const unsigned hi_s = nvfp4_kv::codec::high_half2(pair);
                const int chunk = pass * 4 + p_off;
                const std::uint32_t base = tile_addr + chunk * 8192u + swizzle_chunk(key, 4 * half);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int part = p ^ p_off;
                    const unsigned word = (part & 2) ? ((part & 1) ? r.w : r.z) : ((part & 1) ? r.y : r.x);
                    unsigned vals[4];
                    LongDec::word(word, part < 2 ? lo_s : hi_s, vals);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                                 "r"(base ^ (16u * static_cast<std::uint32_t>(part))), "r"(vals[0]), "r"(vals[1]),
                                 "r"(vals[2]), "r"(vals[3]) : "memory");
                }
            };

            if constexpr (MathGroups == 1) {
                // n0 (128 regs): full 1-tile-ahead prefetch overlaps HBM loads with dec_empty & decode.
                auto fetch_tile_ptrs = [&](std::uint32_t gt, const std::uint8_t* (&data_p)[2],
                                           const std::uint8_t* (&scale_p)[2], std::uint8_t (&rmask_out)[2]) {
                    const std::uint32_t first = (gt - swa_tiles) * kTileKeys;
                    const std::uint32_t valid = min_u32(kTileKeys, union_count - first);
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        fetch_one_key(first, valid, ks * 32 + k_grp, data_p[ks], scale_p[ks], rmask_out[ks]);
                    }
                };
                auto issue_loads = [&](const std::uint8_t* const (&data_p)[2], const std::uint8_t* const (&scale_p)[2],
                                       uint4 (&raw_out)[4], unsigned (&sc_out)[4]) {
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const auto* dp = data_p[ks];
                        const auto* sp = scale_p[ks];
                        if (dp != nullptr) {
                            raw_out[2 * ks + 0] = __ldg(reinterpret_cast<const uint4*>(dp + k_lane * 16));
                            raw_out[2 * ks + 1] = __ldg(reinterpret_cast<const uint4*>(dp + 128 + k_lane * 16));
                            sc_out[2 * ks + 0] = __ldg(reinterpret_cast<const std::uint16_t*>(sp + k_lane * 2));
                            sc_out[2 * ks + 1] = __ldg(reinterpret_cast<const std::uint16_t*>(sp + 16 + k_lane * 2));
                        } else {
                            raw_out[2 * ks + 0] = make_uint4(0, 0, 0, 0);
                            raw_out[2 * ks + 1] = make_uint4(0, 0, 0, 0);
                            sc_out[2 * ks + 0] = 0u;
                            sc_out[2 * ks + 1] = 0u;
                        }
                    }
                };

                const std::uint8_t* dptr_cur[2];
                const std::uint8_t* sptr_cur[2];
                std::uint8_t mask_cur[2];
                fetch_tile_ptrs(first_long_gt, dptr_cur, sptr_cur, mask_cur);

                uint4 raw_cur[4];
                unsigned sc_cur[4];
                issue_loads(dptr_cur, sptr_cur, raw_cur, sc_cur);

                const std::uint8_t* dptr_nxt[2] = {nullptr, nullptr};
                const std::uint8_t* sptr_nxt[2] = {nullptr, nullptr};
                std::uint8_t mask_nxt[2] = {0, 0};
                if (long_my > 1) fetch_tile_ptrs(first_long_gt + 1, dptr_nxt, sptr_nxt, mask_nxt);

                for (std::uint32_t k = 0; k < long_my; ++k) {
                    const std::uint32_t lt = swa_my + k;
                    const int buf = lt & 1;

                    uint4 raw_nxt[4];
                    unsigned sc_nxt[4];
                    if (k + 1 < long_my) issue_loads(dptr_nxt, sptr_nxt, raw_nxt, sc_nxt);

                    if (lt >= 2) mbarrier_wait_hw(dec_empty_addr + buf * 8u, ((lt >> 1) - 1) & 1);
                    const std::uint32_t tile_addr = smem_base + kDecOffset + buf * kTileBytes;
                    const std::uint32_t mask_buf = tile_masks_addr + buf * kTileKeys;

                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int key = ks * 32 + k_grp;
                        if (k_lane == 0) smem_stu8(mask_buf + static_cast<std::uint32_t>(key), mask_cur[ks]);
                        decode_one_pass(tile_addr, key, 0, raw_cur[2 * ks + 0], sc_cur[2 * ks + 0]);
                        decode_one_pass(tile_addr, key, 1, raw_cur[2 * ks + 1], sc_cur[2 * ks + 1]);
                    }
                    fence_proxy_async_shared();
                    mbarrier_arrive_addr(dec_full_addr + buf * 8u);

                    if (k + 1 < long_my) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            raw_cur[i] = raw_nxt[i];
                            sc_cur[i] = sc_nxt[i];
                        }
                        mask_cur[0] = mask_nxt[0];
                        mask_cur[1] = mask_nxt[1];
                        if (k + 2 < long_my) fetch_tile_ptrs(first_long_gt + k + 2, dptr_nxt, sptr_nxt, mask_nxt);
                    }
                }
            } else {
                // h1 (4 WGs: 2 Decoder WGs @ 48 regs -> kKeysPerStep=32, kKeySteps=2!):
                // Minimal live registers across dec_empty (0 spills in 48 regs!).
                for (std::uint32_t k = 0; k < long_my; ++k) {
                    const std::uint32_t lt = swa_my + k;
                    const int buf = lt & 1;
                    const std::uint32_t first = (first_long_gt + k - swa_tiles) * kTileKeys;
                    const std::uint32_t valid = min_u32(kTileKeys, union_count - first);

                    const std::uint8_t* dp0;
                    const std::uint8_t* sp0;
                    std::uint8_t rm0;
                    fetch_one_key(first, valid, k_grp, dp0, sp0, rm0);
                    uint4 r0 = dp0 ? __ldg(reinterpret_cast<const uint4*>(dp0 + k_lane * 16)) : make_uint4(0, 0, 0, 0);
                    uint4 r1 = dp0 ? __ldg(reinterpret_cast<const uint4*>(dp0 + 128 + k_lane * 16)) : make_uint4(0, 0, 0, 0);
                    unsigned s0 = sp0 ? __ldg(reinterpret_cast<const std::uint16_t*>(sp0 + k_lane * 2)) : 0u;
                    unsigned s1 = sp0 ? __ldg(reinterpret_cast<const std::uint16_t*>(sp0 + 16 + k_lane * 2)) : 0u;

                    if (lt >= 2) mbarrier_wait_hw(dec_empty_addr + buf * 8u, ((lt >> 1) - 1) & 1);
                    const std::uint32_t tile_addr = smem_base + kDecOffset + buf * kTileBytes;
                    const std::uint32_t mask_buf = tile_masks_addr + buf * kTileKeys;

                    if (k_lane == 0) smem_stu8(mask_buf + static_cast<std::uint32_t>(k_grp), rm0);
                    decode_one_pass(tile_addr, k_grp, 0, r0, s0);
                    fetch_one_key(first, valid, 32 + k_grp, dp0, sp0, rm0);
                    r0 = dp0 ? __ldg(reinterpret_cast<const uint4*>(dp0 + k_lane * 16)) : make_uint4(0, 0, 0, 0);
                    s0 = sp0 ? __ldg(reinterpret_cast<const std::uint16_t*>(sp0 + k_lane * 2)) : 0u;
                    decode_one_pass(tile_addr, k_grp, 1, r1, s1);
                    r1 = dp0 ? __ldg(reinterpret_cast<const uint4*>(dp0 + 128 + k_lane * 16)) : make_uint4(0, 0, 0, 0);
                    s1 = sp0 ? __ldg(reinterpret_cast<const std::uint16_t*>(sp0 + 16 + k_lane * 2)) : 0u;
                    if (k_lane == 0) smem_stu8(mask_buf + static_cast<std::uint32_t>(32 + k_grp), rm0);
                    decode_one_pass(tile_addr, 32 + k_grp, 0, r0, s0);
                    decode_one_pass(tile_addr, 32 + k_grp, 1, r1, s1);
                    fence_proxy_async_shared();
                    mbarrier_arrive_addr(dec_full_addr + buf * 8u);
                }
            }
        }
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
                raw = *reinterpret_cast<const uint4*>(in.q.row(span.row_begin + row) + head * kDim + d0);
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
                                                            const Acc (&o)[8], int tid) {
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
                const float m_fin = smem_ldf32(final_m_addr + n * 4u);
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

    __device__ __forceinline__ static void mma_loop(const KernelArguments& args, context::QuerySpan span, SwaKeys swa,
                                                    std::uint32_t smem_base, std::uint32_t dec_full_addr,
                                                    std::uint32_t dec_empty_addr) {
        const auto& in = args.in;
        const int tid = MathGroups > 1 ? static_cast<int>(threadIdx.x) & (kWarpgroup - 1)
                                       : static_cast<int>(threadIdx.x);
        const int math_group = MathGroups > 1 ? static_cast<int>(threadIdx.x) >> 7 : 0;
        const int head_group = MathGroups > 1 ? math_group : (HeadGroups > 1 ? static_cast<int>(blockIdx.z) : 0);
        const int barrier = kMmaBarrier + math_group;
        const std::uint32_t q_smem_addr = smem_base + kQOffset + static_cast<std::uint32_t>(math_group * kQBytes);
        const std::uint32_t p_smem_addr = smem_base + kPOffset + static_cast<std::uint32_t>(math_group * kPBytes);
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
            smem_stf32(ml_base + static_cast<std::uint32_t>(tid) * 4u, -INFINITY);
        }

        load_q(in, span, q_smem_addr, tid, head_group);
        fence_proxy_async_shared();

        const std::uint32_t swa_count = swa.count();
        const std::uint32_t swa_tiles = (swa_count + kTileKeys - 1) / kTileKeys;
        const bool overlap_union = (!kCluster && args.splits == 1u && swa_tiles >= 2u);
        std::uint32_t union_count = 0u;
        std::uint32_t tile_begin = 0u;
        std::uint32_t my_tiles = swa_tiles;
        if (overlap_union) {
            named_barrier(barrier, kWarpgroup);
        } else {
            cta_barrier();
            union_count = smem_ld32(smem_base + kMetaOffset);
            const std::uint32_t long_tiles = (union_count + kTileKeys - 1) / kTileKeys;
            const std::uint32_t total_tiles = swa_tiles + long_tiles;
            tile_begin = blockIdx.y * total_tiles / args.splits;
            const std::uint32_t tile_end = (blockIdx.y + 1) * total_tiles / args.splits;
            my_tiles = tile_end - tile_begin;
        }

        Acc o[8];
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) o[mt].v[i] = 0.0f;
        }
        float l_run[J][2];
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            l_run[j][0] = 0.0f;
            l_run[j][1] = 0.0f;
        }

        for (std::uint32_t lt = 0; lt < my_tiles; ++lt) {
            const int buf = lt & 1;
            const std::uint32_t gt = tile_begin + lt;
            mbarrier_wait_hw(dec_full_addr + buf * 8u, (lt >> 1) & 1);
            __syncwarp();
            if (overlap_union && lt == 1u) {
                union_count = smem_ld32(smem_base + kMetaOffset);
                my_tiles = swa_tiles + (union_count + kTileKeys - 1) / kTileKeys;
            }
            const bool is_long = gt >= swa_tiles;
            const std::uint32_t first = is_long ? (gt - swa_tiles) * kTileKeys : gt * kTileKeys;
            const std::uint32_t valid_keys =
                is_long ? min_u32(kTileKeys, union_count - first) : min_u32(kTileKeys, swa_count - first);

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

            const float key_factor = is_long ? kLongFactor : 1.0f;
            const float scale2 = kSoftmaxScale * kLog2e * key_factor;
            if (is_long) {
                const std::uint32_t mb = smem_base + kTileMaskOffset + static_cast<std::uint32_t>(buf * kTileKeys);
                const unsigned m0 = static_cast<std::uint32_t>(r0) < valid_keys ? smem_ldu8(mb + r0) : 0u;
                const unsigned m1 = static_cast<std::uint32_t>(r0 + 8) < valid_keys ? smem_ldu8(mb + r0 + 8) : 0u;
                #pragma unroll
                for (int j = 0; j < J; ++j) {
                    const bool valid0 = ((m0 >> j) & 1u) != 0u;
                    const bool valid1 = ((m1 >> j) & 1u) != 0u;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const bool valid = (q < 2 ? valid0 : valid1);
                        s.v[4 * j + q] = valid ? __fmul_rn(s.v[4 * j + q], scale2) : -INFINITY;
                    }
                }
            } else {
                const std::uint32_t k0 = key_position(swa, first + r0);
                const std::uint32_t k1 = key_position(swa, first + r0 + 8);
                #pragma unroll
                for (int j = 0; j < J; ++j) {
                    const std::uint32_t query = span.first_position + j;
                    const std::uint32_t lo = clamp_sub(query + 1, kSparseMlaWindow);
                    const bool valid0 = static_cast<std::uint32_t>(r0) < valid_keys && (k0 >= lo && k0 <= query);
                    const bool valid1 = static_cast<std::uint32_t>(r0 + 8) < valid_keys && (k1 >= lo && k1 <= query);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const bool valid = static_cast<std::uint32_t>(j) < span.row_count && (q < 2 ? valid0 : valid1);
                        s.v[4 * j + q] = valid ? __fmul_rn(s.v[4 * j + q], scale2) : -INFINITY;
                    }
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
                    const float m_prev = smem_ldf32(prev_m_addr + col * 4u);
                    const float m_new = fmaxf(m_prev, v);
                    m_use[e] = m_new == -INFINITY ? 0.0f : m_new;
                    alpha[e] = fast_exp2(m_prev - m_use[e]);
                    if (warp == 0 && g == 0) smem_stf32(next_m_addr + col * 4u, m_new);
                }
                float p[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) p[q] = fast_exp2(s.v[4 * j + q] - m_use[q & 1]);
                #pragma unroll
                for (int e = 0; e < 2; ++e) l_run[j][e] = l_run[j][e] * alpha[e] + p[e] + p[2 + e];
                const unsigned cur0 = pack_half2(p[0] * key_factor, p[1] * key_factor);
                const unsigned cur1 = pack_half2(p[2] * key_factor, p[3] * key_factor);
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
                if (!__all_sync(0xffffffffu, alpha[0] == 1.0f && alpha[1] == 1.0f)) {
                    #pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) o[mt].v[4 * j + q] *= alpha[q & 1];
                    }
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

        const std::uint32_t final_m_addr = ml_base + static_cast<std::uint32_t>((my_tiles & 1) * N * 4);
        if constexpr (!kCluster) {
            stage_normalized(q_smem_addr, sum_base, sink_base, final_m_addr, o, tid);
            return;
        }
        const std::uint32_t stg_base = smem_base + kDecOffset;
        float m_fin[J][2];
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const std::uint32_t col = static_cast<std::uint32_t>(8 * j + 2 * t + e);
                m_fin[j][e] = smem_ldf32(final_m_addr + col * 4u);
            }
        }
        named_barrier(barrier, kWarpgroup);
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const std::uint32_t col = static_cast<std::uint32_t>(8 * j + 2 * t + e);
                if (warp == 0 && g == 0) {
                    const float lsum = ((smem_ldf32(sum_base + col * 4u) + smem_ldf32(sum_base + (N + col) * 4u)) +
                                        smem_ldf32(sum_base + (2 * N + col) * 4u)) +
                                       smem_ldf32(sum_base + (3 * N + col) * 4u);
                    smem_stf32(ml_base + col * 4u, m_fin[j][e]);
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
            const int head_group = MathGroups > 1 ? math_group : (HeadGroups > 1 ? static_cast<int>(blockIdx.z) : 0);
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
                args.out, span.row_begin + local_row, head_group * kHeads + n % kHeads, dim0, x, 0.0f, 1.0f, -INFINITY,
                rope + local_row * kSparseMlaRopeDim, static_cast<std::uint32_t>(local_row) < span.row_count);
        }
    }

    __device__ __forceinline__ static void finish(const KernelArguments& args, context::QuerySpan span,
                                                  std::uint8_t* smem, std::uint32_t smem_base) {
        cta_barrier();
        if constexpr (kCluster) {
            __syncwarp();
            set_max_registers_inc<kFinishRegisters>();
            cluster_arrive_release();
            cluster_wait_acquire();

            constexpr int kBlocks128 = N * (kDim / 128);
            constexpr int kC = 2;
            const int splits = static_cast<int>(args.splits);
            const int rank = static_cast<int>(cluster_rank());
            const int b_begin = rank * kBlocks128 / splits;
            const int b_end = (rank + 1) * kBlocks128 / splits;
            const int c_begin = b_begin * 32;
            const int c_end = b_end * 32;
            const int head_group = HeadGroups > 1 ? static_cast<int>(blockIdx.z) : 0;
            const auto* rope_base = reinterpret_cast<const float*>(smem + kRopeOffset);
            const std::uint32_t sink_base = smem_base + kSinkOffset;
            const std::uint32_t stg_base = smem_base + kDecOffset;
            const std::uint32_t ml_base = smem_base + kMlOffset;

            for (int c_off = c_begin + static_cast<int>(threadIdx.x) * kC; c_off < c_end;
                 c_off += kThreads * kC) {
                const int col = c_off / (kDim / 4);
                const int dim0 = (c_off % (kDim / 4)) * 4;
                const int local_row = col / kHeads;
                const bool valid = static_cast<std::uint32_t>(local_row) < span.row_count;
                const std::uint32_t stg_addr = stg_base + 4u * static_cast<std::uint32_t>(staging_offset(col, dim0));
                const std::uint32_t ml_addr = ml_base + 4u * static_cast<std::uint32_t>(col);

                float4 v[kMaxSplits][kC];
                float m[kMaxSplits];
                float l[kMaxSplits];
                #pragma unroll
                for (int k = 0; k < kMaxSplits; ++k) {
                    if (valid && k < splits) {
                        const std::uint32_t st = map_rank(stg_addr, k);
                        const std::uint32_t ma = map_rank(ml_addr, k);
                        v[k][0] = ld_cluster_f4_free(st);
                        v[k][1] = ld_cluster_f4_free(st + 16u);
                        m[k] = ld_cluster_f32_free(ma);
                        l[k] = ld_cluster_f32_free(ma + 4u * N);
                    }
                }
                float mm = -INFINITY;
                #pragma unroll
                for (int k = 0; k < kMaxSplits; ++k) {
                    if (valid && k < splits) mm = fmaxf(mm, m[k]);
                }
                const float mu = mm == -INFINITY ? 0.0f : mm;
                float lsum = 0.0f;
                float4 acc[kC] = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
                #pragma unroll
                for (int k = 0; k < kMaxSplits; ++k) {
                    if (valid && k < splits) {
                        const float a = exp2f(m[k] - mu);
                        lsum = fmaf(l[k], a, lsum);
                        #pragma unroll
                        for (int c = 0; c < kC; ++c) {
                            acc[c].x = fmaf(v[k][c].x, a, acc[c].x);
                            acc[c].y = fmaf(v[k][c].y, a, acc[c].y);
                            acc[c].z = fmaf(v[k][c].z, a, acc[c].z);
                            acc[c].w = fmaf(v[k][c].w, a, acc[c].w);
                        }
                    }
                }
                store_ctx_chunks<HeadGroups * kHeads, kC>(
                    args.out, span.row_begin + local_row, head_group * kHeads + col % kHeads,
                    dim0, acc, mm, lsum, smem_ldf32(sink_base + static_cast<std::uint32_t>(col) * 4u),
                    rope_base + local_row * kSparseMlaRopeDim, valid);
            }
            cluster_arrive_release();
            cluster_wait_acquire();
        } else {
            if constexpr (MathGroups > 1) {
                __syncwarp();
                set_max_registers_inc<128>();
            }
            store_normalized(args, span, smem_base + kQOffset, reinterpret_cast<const float*>(smem + kRopeOffset));
        }
    }

    __device__ static void run(const KernelArguments& args) {
        extern __shared__ unsigned char raw_shared[];
        auto* smem = reinterpret_cast<std::uint8_t*>(
            (reinterpret_cast<std::uintptr_t>(raw_shared) + 1023) & ~static_cast<std::uintptr_t>(1023));
        const std::uint32_t smem_base = shared_address(smem);
        const std::uint32_t dec_full_addr = smem_base + kBarrierOffset + 8u;
        const std::uint32_t dec_empty_addr = dec_full_addr + 16u;

        const auto& in = args.in;
        wait_prerequisite_grid();
        allow_dependent_grid();
        const auto rows = live_rows(in, args.cap);
        if (blockIdx.x >= live_requests(in)) return;
        const auto span = in.query_spans[blockIdx.x];
        if (span.row_count == 0 || span.row_count > Rows ||
            span.row_begin >= rows || span.row_count > rows - span.row_begin) {
            return;
        }
        const auto swa = request_swa(in, span, blockIdx.x);
        if (swa.count() == 0u && !request_has_long_kv(in, blockIdx.x)) {
            if (blockIdx.y == 0u) {
                const int head_begin =
                    MathGroups > 1 ? 0 : (HeadGroups > 1 ? static_cast<int>(blockIdx.z) * kHeads : 0);
                const int head_count = MathGroups > 1 ? (HeadGroups * kHeads) : kHeads;
                zero_ctx_rows<HeadGroups * kHeads, kThreads>(
                    args.out, span.row_begin, span.row_count, head_begin, head_count, threadIdx.x);
            }
            return;
        }

        if (threadIdx.x == 0) {
            auto* dec_full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset + 8u);
            auto* dec_empty = dec_full + 2;
            for (int s = 0; s < 2; ++s) {
                mbarrier_init(dec_full + s, kDecoderThreads);
                mbarrier_init(dec_empty + s, kMathThreads);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x < kMathThreads) {
            set_max_registers_inc<kMmaRegisters>();
            mma_loop(args, span, swa, smem_base, dec_full_addr, dec_empty_addr);
            set_max_registers_dec<kOtherRegisters>();
        } else {
            set_max_registers_dec<kOtherRegisters>();
            decode_loop(args, span, swa, blockIdx.x, smem_base, dec_full_addr, dec_empty_addr);
        }
        finish(args, span, smem, smem_base);
    }
};

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
