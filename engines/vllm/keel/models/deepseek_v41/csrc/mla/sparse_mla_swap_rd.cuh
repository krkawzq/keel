#pragma once

// Swap-AB, register-direct family (C1-RD): keys are the WGMMA M dimension
// (64 per tile), N = heads. K and V^T A-fragments are decoded straight from
// the raw records in shared memory into registers; Q^T and P^T are the B
// descriptors.
//
// Warp roles: one producer warpgroup gathers whole records (per-record bulk
// copies or 16-byte cp.async). Consumer warpgroups form Wk tile groups that
// take alternate tiles; inside a group, Wd warpgroups split the 512 dims:
// each computes a partial S^T over its dims (summed through shared memory in
// a fixed order) and owns the O^T rows of its dims. Groups merge at the end;
// split-KV partials merge in the last CTA to arrive (E3). The epilogue does
// inverse RoPE and act_quant into the wo_a ctx layout.
//
// No WGMMA group stays in flight across a loop back edge: ptxas serializes
// every WGMMA of the function when one does.

#include "sparse_mla_instances.h"
#include "common/kv_format.cuh"
#include "common/sm90_tma.cuh"
#include "sparse_mla_common.cuh"

#ifndef ABLATE
#define ABLATE 0
#endif

#ifdef DEEPSEEK_V41_SPARSE_MLA_TRACE
#include <cstdio>
// Timeline of CTA (0, 0): per thread up to 64 events (globaltimer, label,
// value), written without atomics so tracing barely perturbs the timeline.
__device__ unsigned long long g_sparse_mla_trace[512][256][2];
__device__ __forceinline__ unsigned* sparse_mla_trace_counter() {
    __shared__ unsigned counter[512];
    return counter;
}
#define TRACE_INIT() (sparse_mla_trace_counter()[threadIdx.x] = 0)
#define TRACE_POINT(cond, label, value)                                                              \
    do {                                                                                             \
        if ((cond) && blockIdx.x == 0 && blockIdx.y == gridDim.y - 1) {                                        \
            unsigned long long ns_;                                                                  \
            asm volatile("mov.u64 %0, %%clock64;" : "=l"(ns_));                                  \
            const unsigned i_ = sparse_mla_trace_counter()[threadIdx.x]++;                           \
            if (i_ < 256) {                                                                           \
                g_sparse_mla_trace[threadIdx.x][i_][0] = ns_;                                        \
                g_sparse_mla_trace[threadIdx.x][i_][1] =                                             \
                    (static_cast<unsigned long long>(label) << 32) | static_cast<unsigned>(value);   \
            }                                                                                        \
        }                                                                                            \
    } while (0)
// Per-CTA globaltimer stamps (entry, wait, loop end, tail start, end) for
// the cross-CTA view; only the first thread of each CTA writes.
__device__ unsigned long long g_sparse_mla_cta_stamp[4096][5];
__device__ long long g_sparse_mla_tail_cyc[4096][6];
#define TAIL_CYC(k)                                                                                    \
    do {                                                                                               \
        if (threadIdx.x == 0) {                                                                        \
            const unsigned b_ = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);       \
            if (b_ < 4096) g_sparse_mla_tail_cyc[b_][k] = clock64();                                    \
        }                                                                                              \
    } while (0)
#define CTA_STAMP(k)                                                                                   \
    do {                                                                                               \
        unsigned long long ns_;                                                                        \
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns_));                                       \
        const unsigned b_ = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);           \
        if (b_ < 4096) g_sparse_mla_cta_stamp[b_][k] = ns_;                                            \
    } while (0)
#define PROF_MARK(slot)                                        \
    do {                                                       \
        const long long now_ = clock64();                      \
        prof_[slot] += now_ - prof_last_;                      \
        prof_last_ = now_;                                     \
    } while (0)
#else
#define TAIL_CYC(k) \
    do {            \
    } while (0)
#define CTA_STAMP(k) \
    do {             \
    } while (0)
#define PROF_MARK(slot) \
    do {                \
    } while (0)
#define TRACE_INIT() \
    do {             \
    } while (0)
#define TRACE_POINT(cond, label, value) \
    do {                                \
    } while (0)
#endif

namespace deepseek_v41::kernels::sm90a::sparse_mla {

// Raw stage: 64 records of either kind, data rows then scale rows.
inline constexpr int kSwaStride = 528;   // 16 bytes past a 128-byte multiple: conflict-free quads.
inline constexpr int kLongStride = 272;
inline constexpr int kScaleStride = 32;
inline constexpr int kStageDataBytes = kTileKeys * kSwaStride;
inline constexpr int kStageBytes = kStageDataBytes + kTileKeys * kScaleStride;

struct TileInfo {
    bool long_range;
    std::uint32_t first;  // Canonical index of the first key of its kind.
    std::uint32_t valid;
};

// One CTA's share of a row: split k owns SWA tiles [swa_begin, swa_end) and
// long-range tiles [long_begin, long_end), each kind divided evenly on its
// own. The SWA part depends only on the step's spans and committed rings and
// is known before griddepcontrol.wait; the long-range part reads top-k
// counts, which the directly preceding Indexer writes, so it is filled in
// only after the wait.
struct RowPlan {
    RowBinding bound;
    SwaKeys swa;
    std::uint32_t swa_count;
    std::uint32_t long_count;
    std::uint32_t swa_begin, swa_end;
    std::uint32_t long_begin, long_end;

    __device__ std::uint32_t swa_tiles() const { return swa_end - swa_begin; }
    __device__ std::uint32_t tiles() const { return swa_tiles() + (long_end - long_begin); }

    __device__ TileInfo tile(std::uint32_t lt) const {
        if (lt < swa_tiles()) {
            const std::uint32_t first = (swa_begin + lt) * kTileKeys;
            return {false, first, min_u32(kTileKeys, swa_count - first)};
        }
        const std::uint32_t first = (long_begin + lt - swa_tiles()) * kTileKeys;
        return {true, first, min_u32(kTileKeys, long_count - first)};
    }
};

__device__ __forceinline__ RowPlan plan_swa(const SparseMlaInputs& in, std::uint32_t row, std::uint32_t split,
                                            std::uint32_t splits) {
    RowPlan p;
    p.bound = bind_row(in, row, live_requests(in));
    if (!p.bound.valid()) {
        p.swa = {0u, 0u, 0u, 0u};
        p.swa_count = 0u;
        p.swa_begin = p.swa_end = 0u;
        p.long_count = 0u;
        p.long_begin = p.long_end = 0u;
        return p;
    }
    p.swa = safe_swa_keys(in, in.mode, p.bound.position, p.bound.span, p.bound.request);
    p.swa_count = p.swa.count();
    const std::uint32_t swa_tiles = (p.swa_count + kTileKeys - 1) / kTileKeys;
    p.swa_begin = split * swa_tiles / splits;
    p.swa_end = (split + 1) * swa_tiles / splits;
    p.long_count = 0;
    p.long_begin = p.long_end = 0;
    return p;
}

// After griddepcontrol.wait: a plain load, coherent with the preceding grid.
__device__ __forceinline__ void plan_long(const SparseMlaInputs& in, std::uint32_t row, std::uint32_t split,
                                          std::uint32_t splits, RowPlan& p) {
    if (!p.bound.valid() || !request_has_long_kv(in, p.bound.request)) {
        p.long_count = 0u;
        p.long_begin = p.long_end = 0u;
        return;
    }
    std::uint32_t count;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(count) : "l"(in.topk_counts + row) : "memory");
    const std::int32_t raw_count = static_cast<std::int32_t>(count);
    p.long_count = raw_count > 0 ? min_u32(static_cast<std::uint32_t>(raw_count), kSparseMlaTopK) : 0u;
    const std::uint32_t long_tiles = (p.long_count + kTileKeys - 1) / kTileKeys;
    p.long_begin = split * long_tiles / splits;
    p.long_end = (split + 1) * long_tiles / splits;
}

template <int Heads>
struct Partial {
    float o[Heads][kDim];
    float m[Heads];
    float l[Heads];
};

// How the producer warpgroup gathers records (F).
enum class Load { bulk, cp_async };

// Long-range word codec (B). Decodes are exact; the codec's power of two
// (e2m1 x s x 2^kExponent) is folded into the softmax scale and into P of
// long-range tiles instead of being multiplied back per value.
enum class LongCodec { b1, b2, b3, b4 };

template <LongCodec C>
struct LongDecode;

template <>
struct LongDecode<LongCodec::b1> {
    using Codec = nvfp4_kv::codec::B1;
    static constexpr int kExponent = -6;
    __device__ static unsigned scale(unsigned byte) { return e4m3_scale_half2(byte); }
    __device__ static void word(unsigned w, unsigned s, unsigned (&out)[4]) {
        nvfp4_kv::codec::decode_b1(w, s, s, out);
    }
    __device__ static void pair(unsigned a, unsigned b, unsigned s_ab, unsigned (&out)[8]) {
        nvfp4_kv::codec::decode_b1_pair(a, b, s_ab, out);
    }
};

template <>
struct LongDecode<LongCodec::b2> {
    using Codec = nvfp4_kv::codec::B2;
    static constexpr int kExponent = -14;
    __device__ static unsigned scale(unsigned byte) { return e4m3_scale_half2(byte); }
    __device__ static void word(unsigned w, unsigned s, unsigned (&out)[4]) {
        nvfp4_kv::codec::decode_b2(w, s, s, out);
    }
    __device__ static void pair(unsigned a, unsigned b, unsigned s_ab, unsigned (&out)[8]) {
        unsigned x[4], y[4];
        nvfp4_kv::codec::decode_b2(a, x);
        nvfp4_kv::codec::decode_b2(b, y);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            out[2 * r] = hmul2(prmt(x[r], y[r], 0x5410), s_ab);
            out[2 * r + 1] = hmul2(prmt(x[r], y[r], 0x7632), s_ab);
        }
    }
};

template <>
struct LongDecode<LongCodec::b3> {
    using Codec = nvfp4_kv::codec::B3;
    static constexpr int kExponent = 0;
    __device__ static unsigned scale(unsigned byte) {
        return nvfp4_kv::codec::f16x2_scale_to_bf16x2<0>(e4m3_scale_half2(byte));
    }
    __device__ static void word(unsigned w, unsigned s, unsigned (&out)[4]) {
        nvfp4_kv::codec::decode_b3(w, s, s, out);
    }
    __device__ static void pair(unsigned a, unsigned b, unsigned s_ab, unsigned (&out)[8]) {
        unsigned x[4], y[4];
        nvfp4_kv::codec::decode_b3(a, x);
        nvfp4_kv::codec::decode_b3(b, y);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            out[2 * r] = bmul2(prmt(x[r], y[r], 0x5410), s_ab);
            out[2 * r + 1] = bmul2(prmt(x[r], y[r], 0x7632), s_ab);
        }
    }
};

template <>
struct LongDecode<LongCodec::b4> {
    using Codec = nvfp4_kv::codec::B4;
    static constexpr int kExponent = -7;
    __device__ static unsigned scale(unsigned byte) {
        return nvfp4_kv::codec::f16x2_scale_to_bf16x2<119>(e4m3_scale_half2(byte));
    }
    __device__ static void word(unsigned w, unsigned s, unsigned (&out)[4]) {
        nvfp4_kv::codec::decode_b4(w, s, s, out);
    }
    __device__ static void pair(unsigned a, unsigned b, unsigned s_ab, unsigned (&out)[8]) {
        unsigned x[4], y[4];
        nvfp4_kv::codec::decode_b4(a, x);
        nvfp4_kv::codec::decode_b4(b, y);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            out[2 * r] = bmul2(prmt(x[r], y[r], 0x5410), s_ab);
            out[2 * r + 1] = bmul2(prmt(x[r], y[r], 0x7632), s_ab);
        }
    }
};

// Two scale operands (low half from a, high half from b) of a LongDecode.
template <LongCodec C>
__device__ __forceinline__ unsigned long_scale_pair(unsigned a, unsigned b) {
    return prmt(LongDecode<C>::scale(a), LongDecode<C>::scale(b), 0x5410);
}

template <int Heads, mma::Type T, int Wd, int Wk, int Stages, Load Gather, LongCodec Codec, bool Debug>
struct SwapRd {
    static_assert(Wd == 1 || Wd == 2);
    // Tile groups take alternate tiles over one stage ring; a stage's
    // consecutive phases must belong to one group, or a group waiting on a
    // later phase passes on the parity of an earlier one still in flight.
    static_assert(Wk == 1 || Stages % Wk == 0,
                  "tile groups alternate over the stage ring: each stage's phases must stay with one group");
    static_assert(T == mma::Type::f16 ? (Codec == LongCodec::b1 || Codec == LongCodec::b2)
                                      : (Codec == LongCodec::b3 || Codec == LongCodec::b4));
    static constexpr int N = Heads;
    static constexpr int kCtxHeads = Heads;
    static constexpr int J = N / 8;              // 8-column blocks of the accumulators.
    static constexpr int kGroupWgs = Wd;
    static constexpr int kConsumerWgs = Wd * Wk;
    static constexpr int kConsumers = kConsumerWgs * kWarpgroup;
    static constexpr int kThreads = kConsumers + kWarpgroup;  // The last warpgroup produces.
    static constexpr int kMtiles = 8 / Wd;        // O^T m-tiles per warpgroup.
    static constexpr int kBatches = 8 / Wd;       // QK batches (4 k-steps each) per warpgroup.
    static constexpr int kDimsPerThread = 16 / Wd;
    // setmaxnreg moves registers inside the CTA's launch allocation (ptxas
    // gives every thread the launch-bound maximum); asking the consumers for
    // more than the producer frees would block forever.
    static constexpr int kLaunchRegisters = (65536 / kThreads) / 8 * 8 > 255 ? 255 : (65536 / kThreads) / 8 * 8;
    static constexpr int kProducerRegisters = 40;
    static constexpr int kConsumerRegisters = kConsumerWgs == 1
        ? 0
        : ((kLaunchRegisters * kThreads - kProducerRegisters * kWarpgroup) / kConsumers / 8 * 8 > 248
               ? 248
               : (kLaunchRegisters * kThreads - kProducerRegisters * kWarpgroup) / kConsumers / 8 * 8);
    static_assert(kConsumerWgs == 1 || kConsumerRegisters >= kLaunchRegisters);
    using Mma = mma::Wgmma<N, T>;
    using Acc = mma::Acc<N>;
    using LongDec = LongDecode<Codec>;
    static constexpr float kLongFactor = static_cast<float>(1u << -LongDec::kExponent);

    // Shared-memory layout (offsets from a 1024-aligned base).
    static constexpr int kQBytes = 8 * N * 128;
    static constexpr int kPBytes = kConsumerWgs * 2 * N * 128;
    static constexpr int kQOffset = 0;
    static constexpr int kPOffset = kQOffset + kQBytes;
    static constexpr int kStageOffset = (kPOffset + kPBytes + 1023) / 1024 * 1024;
    static constexpr int kExchangeOffset = kStageOffset + Stages * kStageBytes;
    static constexpr int kExchangeBytes = Wd > 1 ? Wk * 2 * Wd * kWarpgroup * (N / 2) * 4 : 0;
    static constexpr int kMaxOffset = kExchangeOffset + kExchangeBytes;
    static constexpr int kSumOffset = kMaxOffset + kConsumerWgs * 4 * N * 4;
    static constexpr int kBarrierOffset = kSumOffset + kConsumerWgs * 4 * N * 4;
    static constexpr int kFlagOffset = kBarrierOffset + 2 * Stages * 8;
    static constexpr int kTableOffset = (kFlagOffset + 16 + 15) / 16 * 16;
    static constexpr int kSharedBytes = kTableOffset + 2 * kSparseMlaTopK * 8 + 1024;  // Slack for the alignment.
    static constexpr int kMergeFloats = kWarpgroup * (kMtiles * N / 2);  // One warpgroup's O^T fragments.
    static_assert(Wk == 1 || (Wk - 1) * kGroupWgs * (kMergeFloats + 2 * N) * 4 <= Stages * kStageBytes,
                  "group merge reuses the stages");
    static_assert(kSharedBytes <= 227 * 1024);

    // Named barriers: 1 all consumers, 2 + k tile group k, 6 + wg one warpgroup, 15 producer.
    static constexpr int kAllBarrier = 1;
    __device__ static int group_barrier(int k) { return 2 + k; }
    __device__ static int warpgroup_barrier(int wg) { return 6 + wg; }

    static std::size_t workspace_bytes(std::uint32_t rows, std::uint32_t splits) {
        return (rows * sizeof(std::uint32_t) + 255) / 256 * 256 +
               static_cast<std::size_t>(rows) * splits * sizeof(Partial<Heads>);
    }

    __device__ static mma::SharedDescriptor descriptor(const void* p) {
        return wgmma::make_shared_descriptor(p, 16, 1024, wgmma::Swizzle::bytes_128);
    }

    // O^T row of m-tile mt in warpgroup dim slice w: thread G holds
    // kDimsPerThread consecutive dims, 2 mt + h of them.
    __device__ static int dim_of(int w, int mt, int G, int h) {
        return (kDim / Wd) * w + kDimsPerThread * G + 2 * mt + h;
    }

    // ---- consumer pieces ---------------------------------------------------

    __device__ static void load_q(const SparseMlaInputs& in, std::uint32_t row, std::uint8_t* q_smem, int ct) {
        const auto* q = in.q.row(row);
        constexpr int kChunks = N * kDim / 8;
        constexpr int kPerThread = (kChunks + kConsumers - 1) / kConsumers;
        uint4 raw[kPerThread];
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int idx = ct + i * kConsumers;
            if (idx < kChunks) raw[i] = __ldg(reinterpret_cast<const uint4*>(q) + idx);
        }
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int idx = ct + i * kConsumers;
            if (idx >= kChunks) continue;
            const int n = idx / (kDim / 8);
            const int d0 = (idx % (kDim / 8)) * 8;
            const unsigned w[4] = {raw[i].x, raw[i].y, raw[i].z, raw[i].w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int d = d0 + 2 * p;
                // inverse of fragment_dim for the pair (d, d + 1)
                const int u = d / 128, t = (d % 128) / 32, m = (d % 32) / 4, hi = (d % 4) / 2;
                const int k = 16 * (8 * u + m) + 2 * t + 8 * hi;
                unsigned v = w[p];
                if constexpr (T == mma::Type::f16) {
                    v = pack_half2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
                }
                const int chunk = k / 64;
                const int byte = (k % 64) * 2;
                asm volatile("st.shared.b32 [%0], %1;" :: "r"(shared_address(q_smem + chunk * N * 128 +
                             swizzle_chunk(n, byte / 16) + byte % 16)), "r"(v) : "memory");
            }
        }
    }

    // Raw record bytes of K batch b (k-steps 4b..4b+3) for the two key rows.
    struct KRaw {
        uint4 x0, x1;
        unsigned e0, e1;
    };

    __device__ static KRaw load_k(const std::uint8_t* stage, bool long_range, int b, int r0, int t) {
        const std::uint8_t* scales = stage + kStageDataBytes;
        const int u = b / 2;
        const int half = b % 2;
        KRaw k;
        if (!long_range) {
            const int offset = 128 * u + 32 * t + 16 * half;
            k.x0 = lds128(stage + r0 * kSwaStride + offset);
            k.x1 = lds128(stage + (r0 + 8) * kSwaStride + offset);
            const int group = 4 * u + t;
            k.e0 = lds8(scales + r0 * kScaleStride + group);
            k.e1 = lds8(scales + (r0 + 8) * kScaleStride + group);
        } else {
            const int offset = 64 * u + 16 * t + 8 * half;  // two words
            const uint2 a0 = lds64(stage + r0 * kLongStride + offset);
            const uint2 a1 = lds64(stage + (r0 + 8) * kLongStride + offset);
            k.x0 = make_uint4(a0.x, a0.y, 0, 0);
            k.x1 = make_uint4(a1.x, a1.y, 0, 0);
            const int group = 8 * u + 2 * t + half;
            k.e0 = lds8(scales + r0 * kScaleStride + group);
            k.e1 = lds8(scales + (r0 + 8) * kScaleStride + group);
        }
        return k;
    }

    // K fragments of one batch: fragment j is k-step 4b + j. Word m of a SWA
    // half (dims 4m..4m+3) gives columns (2t, 2t+1) then (2t+8, 2t+9); a long
    // word i gives two k-steps, register r of its decode being channels
    // (2r, 2r+1) of the word.
    __device__ static void k_fragments(const KRaw& k, bool long_range, unsigned (&a)[4][4]) {
        if (!long_range) {
            unsigned s0, s1;
            if constexpr (T == mma::Type::f16) {
                s0 = ue8m0_f16x2(k.e0);
                s1 = ue8m0_f16x2(k.e1);
            } else {
                s0 = mxfp8_swa::scale_bf16x2(k.e0);
                s1 = mxfp8_swa::scale_bf16x2(k.e1);
            }
            const unsigned w0[4] = {k.x0.x, k.x0.y, k.x0.z, k.x0.w};
            const unsigned w1[4] = {k.x1.x, k.x1.y, k.x1.z, k.x1.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned p0[2], p1[2];
                if constexpr (T == mma::Type::f16) {
                    mxfp8_swa::decode_f16(w0[j], s0, p0);
                    mxfp8_swa::decode_f16(w1[j], s1, p1);
                } else {
                    mxfp8_swa::decode_bf16(w0[j], s0, p0);
                    mxfp8_swa::decode_bf16(w1[j], s1, p1);
                }
                a[j][0] = p0[0];
                a[j][1] = p1[0];
                a[j][2] = p0[1];
                a[j][3] = p1[1];
            }
        } else {
            const unsigned s0 = LongDec::scale(k.e0);
            const unsigned s1 = LongDec::scale(k.e1);
            const unsigned w0[2] = {k.x0.x, k.x0.y};
            const unsigned w1[2] = {k.x1.x, k.x1.y};
            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                unsigned p0[4], p1[4];
                LongDec::word(w0[wi], s0, p0);
                LongDec::word(w1[wi], s1, p1);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    a[2 * wi + h][0] = p0[2 * h];
                    a[2 * wi + h][1] = p1[2 * h];
                    a[2 * wi + h][2] = p0[2 * h + 1];
                    a[2 * wi + h][3] = p1[2 * h + 1];
                }
            }
        }
    }

    // Raw bytes of PV k-step ks (keys 16 ks + {2t, 2t+1, 2t+8, 2t+9}) for the
    // thread's kDimsPerThread dims.
    struct VRaw {
        uint4 x[4];
        unsigned e[4];
    };

    __device__ static VRaw load_v(const std::uint8_t* stage, bool long_range, int ks, int w, int G, int t) {
        const std::uint8_t* scales = stage + kStageDataBytes;
        const int kA = 16 * ks + 2 * t;
        const int keys[4] = {kA, kA + 1, kA + 8, kA + 9};
        const int dim0 = (kDim / Wd) * w + kDimsPerThread * G;
        VRaw v;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (!long_range) {
                if constexpr (Wd == 1) {
                    v.x[q] = lds128(stage + keys[q] * kSwaStride + dim0);
                } else {
                    const uint2 x = lds64(stage + keys[q] * kSwaStride + dim0);
                    v.x[q] = make_uint4(x.x, x.y, 0, 0);
                }
                v.e[q] = lds8(scales + keys[q] * kScaleStride + dim0 / 32);
            } else {
                if constexpr (Wd == 1) {
                    const uint2 x = lds64(stage + keys[q] * kLongStride + dim0 / 2);
                    v.x[q] = make_uint4(x.x, x.y, 0, 0);
                } else {
                    v.x[q] = make_uint4(lds32(stage + keys[q] * kLongStride + dim0 / 2), 0, 0, 0);
                }
                v.e[q] = lds8(scales + keys[q] * kScaleStride + dim0 / 16);
            }
        }
        return v;
    }

    // V^T fragments of one PV k-step for the warpgroup's m-tiles: row g of
    // m-tile mt is dim 2 mt (h = 0), row g + 8 dim 2 mt + 1 (h = 1) of the
    // thread's slice; columns are the key pairs (A, B) and (C, D).
    __device__ static void v_fragments(const VRaw& v, bool long_range, unsigned (&a)[kMtiles][4]) {
        if (!long_range) {
            unsigned s_ab, s_cd;
            if constexpr (T == mma::Type::f16) {
                s_ab = ue8m0_f16x2(v.e[0], v.e[1]);
                s_cd = ue8m0_f16x2(v.e[2], v.e[3]);
            } else {
                s_ab = mxfp8_swa::scale_bf16x2(v.e[0], v.e[1]);
                s_cd = mxfp8_swa::scale_bf16x2(v.e[2], v.e[3]);
            }
            const unsigned* wA = &v.x[0].x;
            const unsigned* wB = &v.x[1].x;
            const unsigned* wC = &v.x[2].x;
            const unsigned* wD = &v.x[3].x;
            #pragma unroll
            for (int q = 0; q < kDimsPerThread / 4; ++q) {
                unsigned ab[4], cd[4];
                if constexpr (T == mma::Type::f16) {
                    mxfp8_swa::decode_f16_pair(wA[q], wB[q], ab);
                    mxfp8_swa::decode_f16_pair(wC[q], wD[q], cd);
                } else {
                    mxfp8_swa::decode_bf16_pair(wA[q], wB[q], ab);
                    mxfp8_swa::decode_bf16_pair(wC[q], wD[q], cd);
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int mt = 2 * q + c / 2;
                    const int h = c % 2;
                    if constexpr (T == mma::Type::f16) {
                        a[mt][h] = hmul2(ab[c], s_ab);
                        a[mt][2 + h] = hmul2(cd[c], s_cd);
                    } else {
                        a[mt][h] = bmul2(ab[c], s_ab);
                        a[mt][2 + h] = bmul2(cd[c], s_cd);
                    }
                }
            }
        } else {
            const unsigned s_ab = long_scale_pair<Codec>(v.e[0], v.e[1]);
            const unsigned s_cd = long_scale_pair<Codec>(v.e[2], v.e[3]);
            const unsigned* wA = &v.x[0].x;
            const unsigned* wB = &v.x[1].x;
            const unsigned* wC = &v.x[2].x;
            const unsigned* wD = &v.x[3].x;
            #pragma unroll
            for (int wi = 0; wi < kDimsPerThread / 8; ++wi) {
                unsigned ab[8], cd[8];
                LongDec::pair(wA[wi], wB[wi], s_ab, ab);
                LongDec::pair(wC[wi], wD[wi], s_cd, cd);
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int mt = 4 * wi + s / 2;
                    a[mt][s % 2] = ab[s];
                    a[mt][2 + s % 2] = cd[s];
                }
            }
        }
    }

    template <class Buffer>
    __device__ static void pin_buffer(Buffer& buffer) {
        #pragma unroll
        for (auto& row : buffer) {
            #pragma unroll
            for (auto& v : row) pin(v);
        }
    }

    // ---- kernel ---------------------------------------------------------------

    __device__ static void run(const KernelArguments& args) {
        extern __shared__ unsigned char raw_shared[];
        auto* smem = reinterpret_cast<std::uint8_t*>(
            (reinterpret_cast<std::uintptr_t>(raw_shared) + 1023) & ~static_cast<std::uintptr_t>(1023));
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + Stages;
        auto* flag = reinterpret_cast<std::uint32_t*>(smem + kFlagOffset);

        const auto& in = args.in;
        const std::uint32_t row = blockIdx.x;
        const std::uint32_t split = blockIdx.y;
        TRACE_INIT();
        TRACE_POINT(threadIdx.x == 0, 0, 0);
        RowPlan plan = plan_swa(in, row, split, args.splits);
        if (!plan.bound.valid() || (plan.swa_count == 0u && !request_has_long_kv(in, plan.bound.request))) {
            wait_prerequisite_grid();
            allow_dependent_grid();
            if (split == 0u) zero_ctx_rows<Heads, kThreads>(args.out, row, 1u, 0, Heads, threadIdx.x);
            return;
        }
        TRACE_POINT(threadIdx.x == 0 || threadIdx.x == kConsumers, 1, 0);

        if (threadIdx.x == 0) {
            for (int s = 0; s < Stages; ++s) {
                mbarrier_init(full + s, Gather == Load::bulk ? 1 : kWarpgroup);
                mbarrier_init(empty + s, kGroupWgs * kWarpgroup);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x >= kConsumers) {
            if constexpr (kConsumerWgs > 1) set_max_registers_dec<kProducerRegisters>();
            producer(in, plan, row, split, args.splits, smem, full, empty);
            return;
        }
        if constexpr (kConsumerWgs > 1) set_max_registers_inc<kConsumerRegisters>();

        const int ct = threadIdx.x;
        const int wg = ct / kWarpgroup;
        const int group = wg / Wd;  // tile group
        const int w = wg % Wd;      // dim slice
        const int wt = ct % kWarpgroup;
        const int warp = wt / 32;
        const int lane = wt % 32;
        const int g = lane / 4;
        const int t = lane % 4;
        const int G = 8 * warp + g;
        const int r0 = 16 * warp + g;

        wait_prerequisite_grid();
        DEEPSEEK_V41_TL_MARK(kSparseMla, kWaited);
        DEEPSEEK_V41_TL_MARK(kSparseMla, kTriggered);
        allow_dependent_grid();
        plan_long(in, row, split, args.splits, plan);
        const std::uint32_t tiles = plan.tiles();
        TRACE_POINT(ct == 0, 2, 0);
        if (!(ABLATE & 64)) load_q(in, row, smem + kQOffset, ct);
        fence_proxy_async_shared();
        named_barrier(kAllBarrier, kConsumers);
        TRACE_POINT(ct == 0, 3, 0);

        Acc o[kMtiles];
        #pragma unroll
        for (int mt = 0; mt < kMtiles; ++mt) {
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) o[mt].v[i] = 0.0f;
        }
        float m_run[J][2];
        float l_run[J][2];
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            m_run[j][0] = m_run[j][1] = -INFINITY;
            l_run[j][0] = l_run[j][1] = 0.0f;
        }

        auto* max_buf = reinterpret_cast<float*>(smem + kMaxOffset) + wg * 4 * N;
        const auto q_desc = descriptor(smem + kQOffset);
        const mma::SharedDescriptor p_desc[2] = {descriptor(smem + kPOffset + (wg * 2) * N * 128),
                                                 descriptor(smem + kPOffset + (wg * 2 + 1) * N * 128)};
        unsigned kf[2][4][4];
        unsigned vf[2][kMtiles][4];

#ifdef DEEPSEEK_V41_SPARSE_MLA_TRACE
        long long prof_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        long long prof_last_ = clock64();
#endif
        int parity = 0;
        const std::uint32_t loop_tiles = (ABLATE & 128) ? 64u : tiles;
        if (ABLATE & 128) {
            if (tiles > 0) mbarrier_wait(full, 0);
            named_barrier(kAllBarrier, kConsumers);
        }
        for (std::uint32_t lt = group; lt < loop_tiles; lt += Wk) {
            const int stage_index = (ABLATE & 128) ? 0 : lt % Stages;
            const std::uint8_t* stage = smem + kStageOffset + stage_index * kStageBytes;
            TileInfo tile = plan.tile((ABLATE & 128) ? 0 : lt);
            if (ABLATE & 256) tile.long_range = false;
            PROF_MARK(7);
            if (!(ABLATE & 128)) mbarrier_wait(full + stage_index, (lt / Stages) & 1);
            TRACE_POINT(wt == 0, 4, lt);
            PROF_MARK(0);

            // S^T = K Q^T over this warpgroup's k-steps, 4 per WGMMA group.
            Acc s;
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) s.v[i] = 0.0f;
            {
                const int b0 = kBatches * w;
                KRaw kraw[2];
                kraw[0] = load_k(stage, tile.long_range, b0, r0, t);
                #pragma unroll
                for (int bb = 0; bb < kBatches; ++bb) {
                    const int b = b0 + bb;
                    if (bb + 1 < kBatches) kraw[(bb + 1) % 2] = load_k(stage, tile.long_range, b + 1, r0, t);
                    if (bb >= 2) {
                        wgmma::wait_group<1>();
                        pin_buffer(kf[bb % 2]);
                    }
                    if (!(ABLATE & 1)) {
                        k_fragments(kraw[bb % 2], tile.long_range, kf[bb % 2]);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            kf[bb % 2][j][0] = kraw[bb % 2].x0.x;
                            kf[bb % 2][j][1] = kraw[bb % 2].x1.y;
                            kf[bb % 2][j][2] = kraw[bb % 2].x0.z;
                            kf[bb % 2][j][3] = kraw[bb % 2].x1.w;
                        }
                    }
                    wgmma::fence();
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ks = 4 * b + j;
                        const auto desc = advance(q_desc, (ks / 4) * N * 128 + (ks % 4) * 32);
                        if (!(ABLATE & 2)) Mma::template rs<wgmma::Accumulate::add>(kf[bb % 2][j], desc, s);
                    }
                    wgmma::commit_group();
                }
                wgmma::wait_group<0>();
                pin_buffer(kf[0]);
                pin_buffer(kf[1]);
                pin(s);
            }
            PROF_MARK(1);

            // Partial S^T of the dim slices, summed in slice order.
            if constexpr (Wd > 1) {
                auto* xbuf = reinterpret_cast<float*>(smem + kExchangeOffset) +
                             (static_cast<std::size_t>(group * 2 + parity) * Wd) * kWarpgroup * (N / 2);
                float* mine = xbuf + (w * kWarpgroup + wt) * (N / 2);
                #pragma unroll
                for (int i = 0; i < N / 2; i += 4) {
                    *reinterpret_cast<float4*>(mine + i) = make_float4(s.v[i], s.v[i + 1], s.v[i + 2], s.v[i + 3]);
                }
                named_barrier(group_barrier(group), kGroupWgs * kWarpgroup);
                #pragma unroll
                for (int i = 0; i < N / 2; i += 4) {
                    float4 sum = *reinterpret_cast<const float4*>(xbuf + wt * (N / 2) + i);
                    #pragma unroll
                    for (int other = 1; other < Wd; ++other) {
                        const float4 x =
                            *reinterpret_cast<const float4*>(xbuf + (other * kWarpgroup + wt) * (N / 2) + i);
                        sum.x += x.x;
                        sum.y += x.y;
                        sum.z += x.z;
                        sum.w += x.w;
                    }
                    s.v[i] = sum.x;
                    s.v[i + 1] = sum.y;
                    s.v[i + 2] = sum.z;
                    s.v[i + 3] = sum.w;
                }
            }
            TRACE_POINT(wt == 0, 5, lt);
            PROF_MARK(2);

            // Mask, scale to log2 units (long tiles also undo the codec power of
            // two), debug logits.
            const float key_factor = tile.long_range ? kLongFactor : 1.0f;
            const float scale2 = kSoftmaxScale * kLog2e * key_factor;
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int key = r0 + (q >= 2 ? 8 : 0);
                    const bool valid = static_cast<std::uint32_t>(key) < tile.valid;
                    if constexpr (Debug) {
                        if (valid && w == 0) {
                            const int head = 8 * j + 2 * t + (q & 1);
                            const std::uint32_t canonical = (tile.long_range ? plan.swa_count : 0u) + tile.first + key;
                            args.debug_logits[(static_cast<std::size_t>(row) * Heads + head) * kSparseMlaMaxKeys +
                                              canonical] = s.v[4 * j + q] * kSoftmaxScale * key_factor;
                        }
                    }
                    s.v[4 * j + q] = valid ? s.v[4 * j + q] * scale2 : -INFINITY;
                }
            }

            // Column max across the 64 keys: lanes, then the four warps.
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float v = fmaxf(s.v[4 * j + e], s.v[4 * j + 2 + e]);
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
                    if (g == 0) max_buf[warp * N + 8 * j + 2 * t + e] = v;
                }
            }
            named_barrier(warpgroup_barrier(wg), kWarpgroup);
            float alpha[J][2];
            float m_use[J][2];
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = 8 * j + 2 * t + e;
                    const float v = fmaxf(fmaxf(max_buf[col], max_buf[N + col]),
                                          fmaxf(max_buf[2 * N + col], max_buf[3 * N + col]));
                    const float m_new = fmaxf(m_run[j][e], v);
                    m_use[j][e] = m_new == -INFINITY ? 0.0f : m_new;
                    alpha[j][e] = exp2f(m_run[j][e] - m_use[j][e]);
                    m_run[j][e] = m_new;
                }
            }

            // P = exp2(s - m) (BF16-rounded, as the reference), running sums, O rescale.
            unsigned p_pack[J][2];
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                float p[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) p[q] = exp2f(s.v[4 * j + q] - m_use[j][q & 1]);
                #pragma unroll
                for (int e = 0; e < 2; ++e) l_run[j][e] = l_run[j][e] * alpha[j][e] + p[e] + p[2 + e];
                float pr[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) pr[q] = __bfloat162float(__float2bfloat16_rn(p[q])) * key_factor;
                if constexpr (T == mma::Type::f16) {
                    p_pack[j][0] = pack_half2(pr[0], pr[1]);
                    p_pack[j][1] = pack_half2(pr[2], pr[3]);
                } else {
                    p_pack[j][0] = pack_bf162(pr[0], pr[1]);
                    p_pack[j][1] = pack_bf162(pr[2], pr[3]);
                }
                #pragma unroll
                for (int mt = 0; mt < kMtiles; ++mt) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) o[mt].v[4 * j + q] *= alpha[j][q & 1];
                }
            }

            PROF_MARK(3);
            // P^T into this warpgroup's swizzled B tile for the tile parity.
            std::uint8_t* p_smem = smem + kPOffset + (wg * 2 + parity) * N * 128;
            {
                const int qm = lane / 8;
                const int rr = lane % 8;
                #pragma unroll
                for (int j = 0; j + 1 < J; j += 2) {
                    const int n = 8 * (j + qm / 2) + rr;
                    const int chunk = 2 * warp + (qm % 2);
                    stmatrix_x4_trans(p_smem + swizzle_chunk(n, chunk), p_pack[j][0], p_pack[j][1], p_pack[j + 1][0],
                                      p_pack[j + 1][1]);
                }
                if constexpr (J % 2 == 1) {
                    const int n = 8 * (J - 1) + rr;
                    const int chunk = 2 * warp + (qm % 2);
                    stmatrix_x2_trans(p_smem + swizzle_chunk(n, chunk), p_pack[J - 1][0], p_pack[J - 1][1]);
                }
            }
            fence_proxy_async_shared();
            named_barrier(warpgroup_barrier(wg), kWarpgroup);
            TRACE_POINT(wt == 0, 6, lt);
            PROF_MARK(4);

            // O^T += V^T P^T, one WGMMA group per 16 keys.
            {
                VRaw vraw[2];
                vraw[0] = load_v(stage, tile.long_range, 0, w, G, t);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks + 1 < 4) vraw[(ks + 1) % 2] = load_v(stage, tile.long_range, ks + 1, w, G, t);
                    if (ks >= 2) {
                        wgmma::wait_group<1>();
                        pin_buffer(vf[ks % 2]);
                    }
                    if (!(ABLATE & 8)) {
                        v_fragments(vraw[ks % 2], tile.long_range, vf[ks % 2]);
                    } else {
                        #pragma unroll
                        for (int mt = 0; mt < kMtiles; ++mt) {
                            vf[ks % 2][mt][0] = vraw[ks % 2].x[mt % 4].x;
                            vf[ks % 2][mt][1] = vraw[ks % 2].x[mt % 4].y;
                            vf[ks % 2][mt][2] = vraw[ks % 2].x[mt % 4].z;
                            vf[ks % 2][mt][3] = vraw[ks % 2].x[mt % 4].w;
                        }
                    }
                    // Every consumer thread releases the stage after its own last read.
                    if (ks == 3 && !(ABLATE & 128)) mbarrier_arrive(empty + stage_index);
                    wgmma::fence();
                    const auto desc = advance(p_desc[parity], 32 * ks);
                    #pragma unroll
                    for (int mt = 0; mt < kMtiles; ++mt) {
                        if (!(ABLATE & 16)) Mma::template rs<wgmma::Accumulate::add>(vf[ks % 2][mt], desc, o[mt]);
                    }
                    wgmma::commit_group();
                }
                wgmma::wait_group<0>();
                pin_buffer(vf[0]);
                pin_buffer(vf[1]);
                #pragma unroll
                for (int mt = 0; mt < kMtiles; ++mt) pin(o[mt]);
            }
            TRACE_POINT(wt == 0, 7, lt);
            PROF_MARK(5);
            parity ^= 1;
        }
#ifdef DEEPSEEK_V41_SPARSE_MLA_TRACE
        {
            const long long n_ = loop_tiles > static_cast<std::uint32_t>(group) ? (loop_tiles - group + Wk - 1) / Wk : 1;
            for (int slot_ = 0; slot_ < 8; ++slot_) TRACE_POINT(wt == 0, 12 + slot_, static_cast<unsigned>(prof_[slot_] / n_));
        }
#endif

        // Row sums: lanes, then warps of this warpgroup.
        auto* sum_buf = reinterpret_cast<float*>(smem + kSumOffset) + wg * 4 * N;
        float l_tot[J][2];
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = l_run[j][e];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                if (g == 0) sum_buf[warp * N + 8 * j + 2 * t + e] = v;
            }
        }
        named_barrier(kAllBarrier, kConsumers);
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 8 * j + 2 * t + e;
                l_tot[j][e] = ((sum_buf[col] + sum_buf[N + col]) + sum_buf[2 * N + col]) + sum_buf[3 * N + col];
            }
        }

        // Merge the tile groups in order through the (now idle) stages.
        if constexpr (Wk > 1) {
            float* merge = reinterpret_cast<float*>(smem + kStageOffset);
            auto slot = [&](int k) { return merge + ((k - 1) * Wd + w) * (kMergeFloats + 2 * N); };
            if (group > 0) {
                float* mine = slot(group) + wt * (kMtiles * N / 2);
                #pragma unroll
                for (int mt = 0; mt < kMtiles; ++mt) {
                    #pragma unroll
                    for (int i = 0; i < N / 2; ++i) mine[mt * (N / 2) + i] = o[mt].v[i];
                }
                if (g == 0 && warp == 0) {
                    float* ml = slot(group) + kMergeFloats;
                    #pragma unroll
                    for (int j = 0; j < J; ++j) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            ml[8 * j + 2 * t + e] = m_run[j][e];
                            ml[N + 8 * j + 2 * t + e] = l_tot[j][e];
                        }
                    }
                }
            }
            named_barrier(kAllBarrier, kConsumers);
            if (group > 0) return;
            for (int other = 1; other < Wk; ++other) {
                const float* theirs = slot(other) + wt * (kMtiles * N / 2);
                const float* ml = slot(other) + kMergeFloats;
                #pragma unroll
                for (int j = 0; j < J; ++j) {
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int col = 8 * j + 2 * t + e;
                        const float m1 = ml[col];
                        const float l1 = ml[N + col];
                        const float mm = fmaxf(m_run[j][e], m1);
                        const float mu = mm == -INFINITY ? 0.0f : mm;
                        const float a0 = exp2f(m_run[j][e] - mu);
                        const float a1 = exp2f(m1 - mu);
                        l_tot[j][e] = l_tot[j][e] * a0 + l1 * a1;
                        m_run[j][e] = mm;
                        #pragma unroll
                        for (int mt = 0; mt < kMtiles; ++mt) {
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const int i = 4 * j + 2 * h + e;
                                o[mt].v[i] = o[mt].v[i] * a0 + theirs[mt * (N / 2) + i] * a1;
                            }
                        }
                    }
                }
            }
        }

        if (args.splits > 1) {
            if (!merge_splits(args, row, split, w, G, wt, o, m_run, l_tot, flag)) return;
        }
        TRACE_POINT(wt == 0, 8, 0);
        if (!(ABLATE & 32)) epilogue(args, plan, row, w, G, t, o, m_run, l_tot);
        TRACE_POINT(wt == 0, 9, 0);
    }

    // E3: write this split's partial; the last CTA to arrive merges all of
    // them in split order and returns true. Runs on tile group 0.
    __device__ static bool merge_splits(const KernelArguments& args, std::uint32_t row, std::uint32_t split, int w,
                                        int G, int wt, Acc (&o)[kMtiles], float (&m_run)[J][2],
                                        float (&l_tot)[J][2], std::uint32_t* flag) {
        const int t = (wt % 32) % 4;
        auto* counters = reinterpret_cast<std::uint32_t*>(args.workspace);
        auto* partials = reinterpret_cast<Partial<Heads>*>(
            args.workspace + (args.cap * sizeof(std::uint32_t) + 255) / 256 * 256);
        auto& mine = partials[static_cast<std::size_t>(row) * args.splits + split];
        const int dim0 = dim_of(w, 0, G, 0);
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 8 * j + 2 * t + e;
                float4* dst = reinterpret_cast<float4*>(&mine.o[col][dim0]);
                #pragma unroll
                for (int q = 0; q < kMtiles / 2; ++q) {
                    dst[q] = make_float4(o[2 * q].v[4 * j + e], o[2 * q].v[4 * j + 2 + e], o[2 * q + 1].v[4 * j + e],
                                         o[2 * q + 1].v[4 * j + 2 + e]);
                }
                if (G == 0 && w == 0) {
                    mine.m[col] = m_run[j][e];
                    mine.l[col] = l_tot[j][e];
                }
            }
        }
        __threadfence();
        named_barrier(group_barrier(0), kGroupWgs * kWarpgroup);
        if (threadIdx.x == 0) {
            const std::uint32_t arrived = atomicAdd(counters + row, 1u);
            const bool last = arrived == args.splits - 1;
            if (last) counters[row] = 0;
            *flag = last ? 1u : 0u;
        }
        named_barrier(group_barrier(0), kGroupWgs * kWarpgroup);
        if (*flag == 0) return false;
        __threadfence();
        const auto* all = partials + static_cast<std::size_t>(row) * args.splits;
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 8 * j + 2 * t + e;
                float mm = -INFINITY;
                for (std::uint32_t k = 0; k < args.splits; ++k) mm = fmaxf(mm, __ldcg(&all[k].m[col]));
                const float mu = mm == -INFINITY ? 0.0f : mm;
                float acc[kDimsPerThread];
                #pragma unroll
                for (int i = 0; i < kDimsPerThread; ++i) acc[i] = 0.0f;
                float l = 0.0f;
                for (std::uint32_t k = 0; k < args.splits; ++k) {
                    const float a = exp2f(__ldcg(&all[k].m[col]) - mu);
                    l += __ldcg(&all[k].l[col]) * a;
                    const float4* src = reinterpret_cast<const float4*>(&all[k].o[col][dim0]);
                    #pragma unroll
                    for (int q = 0; q < kDimsPerThread / 4; ++q) {
                        const float4 v = __ldcg(src + q);
                        acc[4 * q] += v.x * a;
                        acc[4 * q + 1] += v.y * a;
                        acc[4 * q + 2] += v.z * a;
                        acc[4 * q + 3] += v.w * a;
                    }
                }
                #pragma unroll
                for (int q = 0; q < kMtiles / 2; ++q) {
                    o[2 * q].v[4 * j + e] = acc[4 * q];
                    o[2 * q].v[4 * j + 2 + e] = acc[4 * q + 1];
                    o[2 * q + 1].v[4 * j + e] = acc[4 * q + 2];
                    o[2 * q + 1].v[4 * j + 2 + e] = acc[4 * q + 3];
                }
                m_run[j][e] = mm;
                l_tot[j][e] = l;
            }
        }
        return true;
    }

    // Inverse RoPE and act_quant of the thread's kDimsPerThread consecutive
    // dims of each of its heads.
    __device__ static void epilogue(const KernelArguments& args, const RowPlan& plan, std::uint32_t row, int w, int G,
                                    int t, Acc (&o)[kMtiles], float (&m_run)[J][2], float (&l_tot)[J][2]) {
        const float* rope = args.in.rope.row(plan.bound.position);
        constexpr std::size_t width = static_cast<std::size_t>(Heads) * kDim;
        const int dim0 = dim_of(w, 0, G, 0);
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int head = 8 * j + 2 * t + e;
                const float sink2 = args.in.sink[head] * kLog2e;
                const float inv = (m_run[j][e] == -INFINITY) ? 0.0f : __frcp_rn(l_tot[j][e] + exp2f(sink2 - m_run[j][e]));
                float v[kDimsPerThread];
                #pragma unroll
                for (int mt = 0; mt < kMtiles; ++mt) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        v[2 * mt + h] = __bfloat162float(__float2bfloat16_rn(o[mt].v[4 * j + 2 * h + e] * inv));
                    }
                }
                if (dim0 >= kRopeBegin) {
                    #pragma unroll
                    for (int p = 0; p < kDimsPerThread / 2; ++p) {
                        const int pair = (dim0 - kRopeBegin) / 2 + p;
                        const float c = rope[pair];
                        const float sn = rope[kRopePairs + pair];
                        const float x = v[2 * p];
                        const float y = v[2 * p + 1];
                        v[2 * p] = __bfloat162float(__float2bfloat16_rn(fmaf(y, sn, x * c)));
                        v[2 * p + 1] = __bfloat162float(__float2bfloat16_rn(fmaf(-x, sn, y * c)));
                    }
                }
                store_ctx<kDimsPerThread>(v, args.out, row, width, static_cast<std::uint32_t>(head * kDim + dim0));
            }
        }
    }

    // ---- producer ----------------------------------------------------------
    //
    // SWA records come from the request's two rings with plain arithmetic.
    // Long records are resolved in one parallel pass (top-k position, then
    // page ID, then the record row) into an address table, so each tile's
    // copies issue without a dependent load.

    __device__ static void resolve_long(const SparseMlaInputs& in, const RowPlan& plan, std::uint32_t first,
                                        std::uint32_t count, const std::uint8_t** table) {
        const int pt = threadIdx.x - kConsumers;
        const std::uint32_t* topk = in.topk_positions.row(blockIdx.x) + first;
        const std::uint32_t* page_ids = in.pages.requests[plan.bound.request].page_ids;
        const std::uint32_t page_count = in.pages.requests[plan.bound.request].page_count;
        const std::uint32_t ratio = in.long_kv == SparseMlaLongKv::c2 ? 2u : 1u;
        const std::uint32_t rows_per_page = in.pages.tokens_per_page / ratio;
        constexpr int kPerThread = kSparseMlaTopK / kWarpgroup;
        std::uint32_t position[kPerThread];
        std::uint32_t page[kPerThread];
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const std::uint32_t j = pt + kWarpgroup * i;
            position[i] = j < count ? load_global(topk + j) : 0u;
        }
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const std::uint32_t j = pt + kWarpgroup * i;
            std::uint32_t p = 0xffffffffu;
            if (j < count) {
                const std::uint32_t p_idx = position[i] / rows_per_page;
                if (p_idx < page_count) {
                    const std::uint32_t cand = load_global(page_ids + p_idx);
                    if (cand < in.latent.num_pages) p = cand;
                }
            }
            page[i] = p;
        }
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const std::uint32_t j = pt + kWarpgroup * i;
            if (j < count) {
                if (page[i] < in.latent.num_pages) {
                    const auto r = in.latent.page(page[i]).row(position[i] % rows_per_page);
                    table[2 * j] = r.data;
                    table[2 * j + 1] = r.scales;
                } else {
                    table[2 * j] = nullptr;
                    table[2 * j + 1] = nullptr;
                }
            }
        }
        named_barrier(15, kWarpgroup);
    }

    // bulk: each of the first 64 threads issues its key's data and scale
    // copies, one expect_tx per tile. cp_async: two threads per key copy
    // 16-byte pieces and arrive through the cp.async completion mechanism;
    // padding keys are zeroed by plain stores.
    __device__ static void producer(const SparseMlaInputs& in, RowPlan plan, std::uint32_t row, std::uint32_t split,
                                    std::uint32_t splits, std::uint8_t* smem, std::uint64_t* full,
                                    std::uint64_t* empty) {
        const int pt = threadIdx.x - kConsumers;
        const auto history = in.swa_history[plan.bound.request].ring;
        const auto current = in.swa_current[plan.bound.request].ring;
        auto** table = reinterpret_cast<const std::uint8_t**>(smem + kTableOffset);
        std::uint32_t long_first = 0;
        for (std::uint32_t lt = 0;; ++lt) {
            if (lt == plan.swa_tiles()) {
                wait_prerequisite_grid();
                plan_long(in, row, split, splits, plan);
                if (plan.long_end > plan.long_begin) {
                    long_first = plan.long_begin * kTileKeys;
                    const std::uint32_t last = min_u32(plan.long_end * kTileKeys, plan.long_count);
                    resolve_long(in, plan, long_first, last - long_first, table);
                    TRACE_POINT(pt == 0, 10, 0);
                }
            }
            if (lt >= plan.tiles()) break;
            const int stage_index = lt % Stages;
            const TileInfo tile = plan.tile(lt);
            if (lt >= Stages) mbarrier_wait(empty + stage_index, ((lt / Stages) - 1) & 1);
            std::uint8_t* stage = smem + kStageOffset + stage_index * kStageBytes;
            const int stride = tile.long_range ? kLongStride : kSwaStride;
            const std::uint32_t data_bytes = tile.long_range ? kLongDataBytes : kSwaDataBytes;
            const std::uint32_t scale_bytes = tile.long_range ? kLongScaleBytes : kSwaScaleBytes;
            const int key = Gather == Load::bulk ? pt : pt / 2;
            const std::uint32_t j = tile.first + key;
            const bool valid = static_cast<std::uint32_t>(key) < tile.valid;
            const auto history_keys = plan.swa.history_count();
            const bool current_key = valid && !tile.long_range && j >= history_keys;
            const std::uint8_t* data = nullptr;
            const std::uint8_t* scales = nullptr;
            if (valid && !current_key) {
                if (tile.long_range) {
                    data = table[2 * (j - long_first)];
                    scales = table[2 * (j - long_first) + 1];
                } else {
                    const auto r = history.row(history.layout.slot_for_position(plan.swa.history_begin + j));
                    data = r.data;
                    scales = r.scales;
                }
            }
            // Count all transfers before either set of issuing lanes runs.
            if constexpr (Gather == Load::bulk) {
                __shared__ std::uint32_t bulk_warp_tx[2];
                const bool zero_invalid = valid && !current_key && data == nullptr;
                if (zero_invalid) {
                    for (std::uint32_t b = 0; b < data_bytes; b += 16) {
                        *reinterpret_cast<uint4*>(stage + key * stride + b) = make_uint4(0, 0, 0, 0);
                    }
                    for (std::uint32_t b = 0; b < scale_bytes; b += 16) {
                        *reinterpret_cast<uint4*>(stage + kStageDataBytes + key * kScaleStride + b) =
                            make_uint4(0, 0, 0, 0);
                    }
                }
                if (tile.valid < kTileKeys) {
                    for (std::uint32_t k = tile.valid + pt / 2; k < kTileKeys; k += kWarpgroup / 2) {
                        for (std::uint32_t b = (pt % 2) * 16; b < data_bytes; b += 32) {
                            *reinterpret_cast<uint4*>(stage + k * stride + b) = make_uint4(0, 0, 0, 0);
                        }
                        *reinterpret_cast<uint4*>(stage + kStageDataBytes + k * kScaleStride + 16 * (pt % 2)) =
                            make_uint4(0, 0, 0, 0);
                    }
                }
                if (tile.valid < kTileKeys || __any_sync(0xffffffffu, zero_invalid)) {
                    fence_proxy_async_shared();
                }
                if (pt < 64) {
                    const std::uint32_t w_cnt =
                        __popc(__ballot_sync(0xffffffffu, valid && (data != nullptr || current_key)));
                    if ((pt & 31) == 0) bulk_warp_tx[pt >> 5] = w_cnt;
                }
                named_barrier(15, kWarpgroup);
                if (pt == 0) {
                    const std::uint32_t total_tx = bulk_warp_tx[0] + bulk_warp_tx[1];
                    mbarrier_arrive_expect_tx(full + stage_index, total_tx * (data_bytes + scale_bytes));
                }
                named_barrier(15, kWarpgroup);
            }
            auto issue = [&](const std::uint8_t* src, const std::uint8_t* src_scales) {
                std::uint8_t* row = stage + key * stride;
                std::uint8_t* scale_row = stage + kStageDataBytes + key * kScaleStride;
                if constexpr (Gather == Load::bulk) {
                    bulk_load(row, src, data_bytes, full + stage_index);
                    bulk_load(scale_row, src_scales, scale_bytes, full + stage_index);
                } else {
                    const int half = pt % 2;
                    for (std::uint32_t b = half * 16; b < data_bytes; b += 32) cp_async16(row + b, src + b);
                    if (16 * half < static_cast<int>(scale_bytes)) cp_async16(scale_row + 16 * half, src_scales + 16 * half);
                    cp_async_arrive(full + stage_index);
                }
            };
            // Let committed keys issue before any lane of a mixed warp waits.
            if (data != nullptr) issue(data, scales);
            if (current_key) {
                wait_prerequisite_grid();
                const auto r = current.row(current.layout.slot_for_position(plan.swa.current_begin + j - history_keys));
                issue(r.data, r.scales);
            }
            if constexpr (Gather == Load::cp_async) {
                if (!valid || (data == nullptr && !current_key)) {
                    const int half = pt % 2;
                    std::uint8_t* row = stage + key * stride;
                    std::uint8_t* scale_row = stage + kStageDataBytes + key * kScaleStride;
                    for (std::uint32_t b = half * 16; b < data_bytes; b += 32) {
                        *reinterpret_cast<uint4*>(row + b) = make_uint4(0, 0, 0, 0);
                    }
                    *reinterpret_cast<uint4*>(scale_row + 16 * half) = make_uint4(0, 0, 0, 0);
                    mbarrier_arrive(full + stage_index);
                }
            }
            TRACE_POINT(pt == 0, 11, lt);
        }
    }
};

#ifdef DEEPSEEK_V41_SPARSE_MLA_TRACE
static void cta_stamp_dump_impl() {
    static unsigned long long buf[4096][5];
    cudaMemcpyFromSymbol(buf, g_sparse_mla_cta_stamp, sizeof buf);
    unsigned long long t0 = ~0ull;
    for (int b = 0; b < 4096; ++b)
        if (buf[b][0] && buf[b][0] < t0) t0 = buf[b][0];
    for (int b = 0; b < 4096; ++b) {
        if (!buf[b][0]) continue;
        std::printf("cta %4d", b);
        for (int k = 0; k < 5; ++k) std::printf(" %8.3f", buf[b][k] ? (buf[b][k] - t0) / 1000.0 : -1.0);
        std::printf("\n");
    }
    static unsigned long long zero[4096][5];
    cudaMemcpyToSymbol(g_sparse_mla_cta_stamp, zero, sizeof zero);
    static long long cyc[4096][6];
    cudaMemcpyFromSymbol(cyc, g_sparse_mla_tail_cyc, sizeof cyc);
    for (int b = 0; b < 4096; ++b) {
        if (!cyc[b][0]) continue;
        std::printf("tail %4d", b);
        for (int k = 1; k < 6; ++k) std::printf(" %7.3f", cyc[b][k] ? (cyc[b][k] - cyc[b][0]) / 1980.0 : -1.0);
        std::printf("\n");
    }
    static long long zc[4096][6];
    cudaMemcpyToSymbol(g_sparse_mla_tail_cyc, zc, sizeof zc);
}
static void trace_dump_impl() {
    static const char* names[] = {"entry", "planned", "cons after wait", "cons q ready", "cons full", "cons staged",
                                  "cons p written", "cons pv done", "cons pre-epilogue", "cons end",
                                  "prod got stage", "prod tile issued", "dec got raw", "dec got buffer", "dec done", "cyc softmax",
                                  "cyc p-write", "cyc pv", "cyc -", "cyc loop-top"};
    static unsigned long long buf[512][256][2];
    cudaMemcpyFromSymbol(buf, g_sparse_mla_trace, sizeof buf);
    unsigned long long t0 = ~0ull;
    for (int t = 0; t < 512; ++t) {
        for (int i = 0; i < 256; ++i) {
            if (buf[t][i][0] && buf[t][i][0] < t0) t0 = buf[t][i][0];
        }
    }
    for (int t = 0; t < 512; ++t) {
        for (int i = 0; i < 256; ++i) {
            if (!buf[t][i][0]) break;
            const unsigned long long label = buf[t][i][1] >> 32;
            std::printf("%9.3f us t%-4d %-18s %u\n", (buf[t][i][0] - t0) / 1980.0, t, label < 20 ? names[label] : "?",
                        static_cast<unsigned>(buf[t][i][1]));
        }
    }
    static unsigned long long zero[512][256][2];
    cudaMemcpyToSymbol(g_sparse_mla_trace, zero, sizeof zero);
}
#endif

template <class Kernel>
__global__ void __launch_bounds__(Kernel::kThreads, 1) sparse_mla_kernel(const __grid_constant__ KernelArguments args) {
    // Launch timeline (common/timeline.cuh): entry and exit wrap every role's
    // path, so the exit mark follows whichever role thread 0 runs.
    DEEPSEEK_V41_TL_MARK(kSparseMla, kEntry);
    if (args.in.device_rows != nullptr) {
        wait_prerequisite_grid();
    }
    const std::uint32_t rows = live_rows(args.in, args.cap);
    if (args.row_base == 0u && blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u) {
        wait_prerequisite_grid();
        zero_fp8_blk128_tail_scales<Kernel::kCtxHeads>(args.out, rows, threadIdx.x, Kernel::kThreads);
    }
    if constexpr (requires { Kernel::kResident; }) {
        Kernel::run(args, rows);
    } else {
        if (blockIdx.x >= rows) {
            wait_prerequisite_grid();
            return;
        }
        Kernel::run(args);
    }
    DEEPSEEK_V41_TL_MARK(kSparseMla, kExit);
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
