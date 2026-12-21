#pragma once

// Rows family (rows_s16): rows x heads are the WGMMA M dimension. A CTA owns
// R consecutive query rows of one request and all H local heads, M = R * H
// <= 64. Its keys are the union of the rows' SWA windows and the union of
// their top-k lists; a per-row mask restores each row's own visibility.
// Records are decoded once per CTA into a 16-bit K-major tile that serves as
// K (QK^T, SS) and, read MN-major, as V (PV).
//
// Warp roles (D3):
// WG0: S = Q K^T over all 512 dims (m64n64k16 SS), softmax, P to registers
// and to shared memory, O[:, 0:256) += P V (RS, V MN-major).
// WG1: O[:, 256:512) += P V (SS, P from shared memory), rescaled by WG0's
// alpha.
// WG2: builds the top-k union, gathers records straight into registers
// (8 keys ahead per warp, page IDs 16 ahead) and decodes them into the
// tile; zero-fills slots past the last key.
// Two tile stages; P and alpha are double-buffered by block parity. The key
// stream is the SWA union (ascending position) followed by the top-k union
// in owner-major order (row 0's list, then each later row's positions not in
// an earlier list), cut into 64-key blocks regardless of kind.
//
// No WGMMA group stays in flight across a loop back edge (ptxas would
// serialize every WGMMA of the function).

#include "common/kv_format.cuh"
#include "sparse_mla_common.cuh"
#include "sparse_mla_instances.h"
#include "sparse_mla_rows_wgmma.cuh"

#include <type_traits>

#ifndef DEEPSEEK_V41_ROWS_ABLATE
#define DEEPSEEK_V41_ROWS_ABLATE 0
#endif
#ifndef DEEPSEEK_V41_ROWS_POLL_NS
#define DEEPSEEK_V41_ROWS_POLL_NS 64
#endif

// Trace builds (DEEPSEEK_V41_ROWS_TRACE): the debug instance writes a timeline of
// CTA 0 instead of logits: per role (WG0, WG1, producer warp 0) up to 256
// events of (globaltimer, label << 32 | value) at debug_logits.
#ifdef DEEPSEEK_V41_ROWS_TRACE
#define ROWS_TRACE(role, counter, label, value)                                                          \
    do {                                                                                                \
        if (Debug && blockIdx.x == 0 && (threadIdx.x % kWarpgroup) == 0 && counter < 256) {            \
            unsigned long long ns_;                                                                     \
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns_));                                     \
            auto* tr_ = reinterpret_cast<unsigned long long*>(args.debug_logits) + ((role) * 256 + counter) * 2; \
            tr_[0] = ns_;                                                                               \
            tr_[1] = (static_cast<unsigned long long>(label) << 32) | static_cast<unsigned>(value);     \
            ++counter;                                                                                  \
        }                                                                                               \
    } while (0)
#else
#define ROWS_TRACE(role, counter, label, value) \
    do {                                        \
    } while (0)
#endif

namespace deepseek_v41::kernels::sm90a::sparse_mla::rows {

// Which ctx forms the epilogue writes.
enum class CtxForm { fp8, bf16, both, bf16_raw };

// Long-range word codec of the decoder (SparseMlaCodec b1..b4).
enum class LongCodecId { b1, b2, b3, b4 };

// mbarrier wait using SM90 hardware timed sleep (avoids software nanosleep
// spin and leaves the shared-memory pipe free for active warps).
__device__ __forceinline__ void wait_phase(std::uint64_t* barrier, std::uint32_t parity) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "wait_phase_hw:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n"
        "@!p bra wait_phase_hw;\n"
        "}\n" :: "r"(shared_address(barrier)), "r"(parity) : "memory");
    __syncwarp();
}

// 16-byte cp.async to a shared address.
__device__ __forceinline__ void cp_async16_raw(std::uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

// One bulk copy into shared memory, completion counted on `barrier`.
__device__ __forceinline__ void bulk_load_raw(std::uint32_t dst, const void* src, std::uint32_t bytes,
                                              std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(shared_address(barrier)) : "memory");
}

__device__ __forceinline__ void bar_arrive(int id, int threads) { named_barrier_arrive(id, threads); }

// Decoded exact values of a 16-channel SWA pair sharing one UE8M0 scale byte.
template <mma::Type T>
__device__ __forceinline__ void decode_swa_pair(uint4 x, unsigned e8, unsigned (&lo)[4], unsigned (&hi)[4]) {
    if constexpr (T == mma::Type::f16) {
        const unsigned h = __half_as_ushort(__float2half_rn(__uint_as_float(e8 << 23)));
        const unsigned s = h * 0x00010001u;
        unsigned a[2], b[2];
        mxfp8_swa::decode_f16(x.x, s, a);
        mxfp8_swa::decode_f16(x.y, s, b);
        lo[0] = a[0]; lo[1] = a[1]; lo[2] = b[0]; lo[3] = b[1];
        mxfp8_swa::decode_f16(x.z, s, a);
        mxfp8_swa::decode_f16(x.w, s, b);
        hi[0] = a[0]; hi[1] = a[1]; hi[2] = b[0]; hi[3] = b[1];
    } else {
        const unsigned s = mxfp8_swa::scale_bf16x2(e8);
        unsigned a[2], b[2];
        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(x.x, s, a);
        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(x.y, s, b);
        lo[0] = a[0]; lo[1] = a[1]; lo[2] = b[0]; lo[3] = b[1];
        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(x.z, s, a);
        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(x.w, s, b);
        hi[0] = a[0]; hi[1] = a[1]; hi[2] = b[0]; hi[3] = b[1];
    }
}

// Decoded exact values of a 16-channel long-range NVFP4 pair sharing one E4M3 scale byte.
template <LongCodecId C>
__device__ __forceinline__ void decode_long_pair(unsigned w0, unsigned w1, unsigned scale_byte,
                                                 unsigned (&lo)[4], unsigned (&hi)[4]) {
    namespace cd = nvfp4_kv::codec;
    const unsigned s16 = e4m3_scale_half2(scale_byte);
    if constexpr (C == LongCodecId::b1) {
        const unsigned s = hmul2(s16, 0x54005400u);  // s * 2^6
        cd::decode_b1<cd::Mix::fma>(w0, s, s, lo);
        cd::decode_b1<cd::Mix::fma>(w1, s, s, hi);
    } else if constexpr (C == LongCodecId::b2) {
        cd::decode_b2<cd::Mix::fma>(w0, lo);
        cd::decode_b2<cd::Mix::fma>(w1, hi);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[i] = hmul2(hmul2(lo[i], 0x74007400u), s16);
            hi[i] = hmul2(hmul2(hi[i], 0x74007400u), s16);
        }
    } else if constexpr (C == LongCodecId::b3) {
        const unsigned s = cd::f16x2_scale_to_bf16x2<0>(s16);
        cd::decode_b3(w0, s, s, lo);
        cd::decode_b3(w1, s, s, hi);
    } else {
        const unsigned s = cd::f16x2_scale_to_bf16x2<119>(s16);
        cd::decode_b4(w0, s, s, lo);
        cd::decode_b4(w1, s, s, hi);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[i] = bmul2(lo[i], 0x43004300u);
            hi[i] = bmul2(hi[i], 0x43004300u);
        }
    }
}

// The rows of one CTA: R consecutive rows of one request.
struct Group {
    std::uint32_t request;
    std::uint32_t row0;      // First global row.
    std::uint32_t rows;      // Valid rows, 1..R.
    std::uint32_t position0; // Position of row0.
    context::QuerySpan span;
};

// Group g in request-major order, each request's rows cut into ceil(n / R)
// groups. False when g is past the last group. Whole warp.
template <int R, bool DeviceCounts = false>
__device__ __forceinline__ bool find_group(const SparseMlaInputs& in, std::uint32_t g, Group& out,
                                          std::uint32_t cap = 0) {
    std::uint32_t rows = 0;
    auto requests = in.request_count;
    if constexpr (DeviceCounts) {
        rows = live_rows(in, cap);
        if (g >= rows) return false;
        requests = live_requests(in);
    }
    const int lane = threadIdx.x % 32;
    std::uint32_t base = 0;
    for (std::uint32_t r0 = 0; r0 < requests; r0 += 32) {
        const std::uint32_t r = r0 + lane;
        std::uint32_t n = 0;
        if (r < requests) {
            const auto span = in.query_spans[r];
            auto count = span.row_count;
            if constexpr (DeviceCounts) {
                count = span.row_begin < rows ? min_u32(count, rows - span.row_begin) : 0;
            }
            n = (count + R - 1) / R;
        }
        std::uint32_t incl = n;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, incl, d);
            if (lane >= d) incl += v;
        }
        const std::uint32_t excl = base + incl - n;
        const unsigned hit = __ballot_sync(0xffffffffu, n > 0 && g >= excl && g < excl + n);
        if (hit != 0) {
            const int src = __ffs(hit) - 1;
            const std::uint32_t req = r0 + src;
            const std::uint32_t first = __shfl_sync(0xffffffffu, excl, src);
            auto span = in.query_spans[req];
            if constexpr (DeviceCounts) span.row_count = min_u32(span.row_count, rows - span.row_begin);
            const std::uint32_t k = g - first;
            out.request = req;
            out.span = span;
            out.row0 = span.row_begin + k * R;
            out.rows = min_u32(R, span.row_count - k * R);
            out.position0 = span.first_position + k * R;
            return true;
        }
        base += __shfl_sync(0xffffffffu, incl, 31);
    }
    return false;
}

// SWA union of the group and each row's visible ranges inside it. History
// keys [hb, he) come first, then current keys [cb, ce). Row i sees history
// positions >= hb_i and current positions in [cb_i, ce_i).
template <int R>
struct SwaUnion {
    std::uint32_t hb, he, cb, ce;
    std::uint32_t row_hb[R], row_cb[R], row_ce[R];

    __device__ std::uint32_t history() const { return he - hb; }
    __device__ std::uint32_t count() const { return (he - hb) + (ce - cb); }
};

template <int R>
__device__ __forceinline__ SwaUnion<R> swa_union(const SparseMlaInputs& in, const Group& grp) {
    SwaUnion<R> u;
    const auto& hist_view = in.swa_history[grp.request];
    const auto history = hist_view.history;
    const bool has_hist = (hist_view.ring.block.data != nullptr);
    const bool has_cur = (in.swa_current[grp.request].ring.block.data != nullptr);
    auto clamp_swa = [&](SwaKeys k) {
        if (!has_hist) k.history_begin = k.history_end = 0u;
        if (!has_cur) k.current_begin = k.current_end = 0u;
        return k;
    };
    const SwaKeys k0 = clamp_swa(swa_keys(in.mode, grp.position0, grp.span, history));
    const SwaKeys kl = clamp_swa(swa_keys(in.mode, grp.position0 + grp.rows - 1, grp.span, history));
    u.hb = k0.history_begin;
    u.he = k0.history_end > u.hb ? k0.history_end : u.hb;
    u.cb = k0.current_begin;
    u.ce = kl.current_end > u.cb ? kl.current_end : u.cb;
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        if (static_cast<std::uint32_t>(i) < grp.rows) {
            const SwaKeys k = clamp_swa(swa_keys(in.mode, grp.position0 + i, grp.span, history));
            u.row_hb[i] = k.history_count() > 0 ? k.history_begin : u.he;
            u.row_cb[i] = k.current_begin;
            u.row_ce[i] = k.current_end;
        } else {
            u.row_hb[i] = u.he;
            u.row_cb[i] = u.ce;
            u.row_ce[i] = u.ce;
        }
    }
    return u;
}

// 2^x; -inf gives 0.
__device__ __forceinline__ float fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <int Heads, int R, mma::Type T, LongCodecId Codec, CtxForm Ctx, bool Debug>
struct RowsS16 {
    static constexpr int H = Heads;
    static constexpr int kCtxHeads = Heads;
    static_assert(R * H <= 64 && R >= 1 && R <= 8);
    static constexpr int kBlock = 64;
    static constexpr int kProducerWgs = 2;
    static constexpr int kProducerThreads = kProducerWgs * kWarpgroup;
    static constexpr int kThreads = (2 + kProducerWgs) * kWarpgroup;
    static constexpr int kMaxUnion = R * kSparseMlaTopK;

    // Shared memory (from a 1024-aligned base).
    // double-buffered P[2] & alpha[2] + dedicated inv_buf eliminate kBarPFree stalls
    // between WG0 and WG1; bf16_raw epilogue reuses dead Q SMEM (32 KiB/WG) for coalesced uint4 stores.
    static constexpr int kQOffset = 0;                                   // [8 planes][64 rows][128 B] (64 KiB)
    static constexpr int kTileBytes = kBlock * kDim * 2;                 // 64 KiB per stage
    static constexpr int kTileOffset = kQOffset + 64 * kDim * 2;
    static constexpr int kPBytes = 64 * kBlock * 2;                      // 8 KiB per stage
    static constexpr int kPOffset = kTileOffset + 2 * kTileBytes;        // 2 stages x [64 rows][64 keys] 16-bit
    static constexpr int kAlphaOffset = kPOffset + 2 * kPBytes;          // 2 stages x 64 floats
    static constexpr int kInvOffset = kAlphaOffset + 2 * 64 * 4;         // 64 floats (1 / denom)
    static constexpr int kMaskOffset = kInvOffset + 64 * 4;              // 2 stages x 64 keys: row-mask byte
    static constexpr int kMetaOffset = kMaskOffset + 2 * kBlock;         // key count, union size
    static constexpr int kBarrierOffset = kMetaOffset + 16;              // full[2], empty[2]
    static constexpr int kScanOffset = kBarrierOffset + 32;              // 8 warp totals
    static constexpr int kSwaUnionOffset = kScanOffset + 32;             // SwaUnion<R> kept in SMEM
    static constexpr int kSharedBytes = kSwaUnionOffset + sizeof(SwaUnion<R>) + 1024;
    static_assert(kSharedBytes <= 227 * 1024);
    // Top-k union of the CTA (global, one slot per SM: one CTA per SM).
    static constexpr int kSmSlots = 256;
    static std::size_t workspace_bytes() { return static_cast<std::size_t>(kSmSlots) * kMaxUnion * 4; }

    // Named barriers.
    static constexpr int kBarPReady0 = 1;
    static constexpr int kBarPReady1 = 2;
    static constexpr int kBarConsumers = 5;
    static constexpr int kBarProducer = 6;
    static constexpr int kBarInv = 7;
    static constexpr int kBarEpi0 = 8;
    static constexpr int kBarEpi1 = 9;

    // Registers per role after setmaxnreg (launch gives 128 each across 4 WGs).
#ifndef DEEPSEEK_V41_ROWS_REGISTERS
#define DEEPSEEK_V41_ROWS_REGISTERS 192, 160, 80
#endif
    static constexpr int kRegisterSplit[3] = {DEEPSEEK_V41_ROWS_REGISTERS};
    static constexpr int kWg0Registers = kRegisterSplit[0];
    static constexpr int kWg1Registers = kRegisterSplit[1];
    static constexpr int kProducerRegisters = kRegisterSplit[2];
    static_assert(kWg0Registers + kWg1Registers + kProducerWgs * kProducerRegisters <= 4 * 128);

    using Mma64 = mma::Wgmma<64, T>;
    using Mma256 = mma::WgmmaTransB256<T>;
    using Acc64 = mma::Acc<64>;
    using Acc256 = mma::Acc<256>;

    __device__ __forceinline__ static mma::SharedDescriptor kmajor(const void* p) {
        return wgmma::make_shared_descriptor(p, 16, 1024, wgmma::Swizzle::bytes_128);
    }
    // V (keys x dims) read MN-major: 64-dim planes are 64-key tiles apart, 8-key groups 1024 B apart.
    __device__ __forceinline__ static mma::SharedDescriptor mnmajor(const void* p) {
        return wgmma::make_shared_descriptor(p, kBlock * 128, 1024, wgmma::Swizzle::bytes_128);
    }

    // Descriptor of base + bytes, computed in place right before its WGMMA
    // (volatile keeps the 64-bit sums from being hoisted and held live).
    __device__ __forceinline__ static mma::SharedDescriptor advance(mma::SharedDescriptor base, std::uint32_t bytes) {
        mma::SharedDescriptor r;
        asm volatile("add.s64 %0, %1, %2;" : "=l"(r.bits) : "l"(base.bits), "l"(static_cast<std::uint64_t>(bytes >> 4)));
        return r;
    }

    // Byte offset of the 16-byte unit holding dims [8u, 8u + 8) of tile row r.
    __device__ __forceinline__ static std::uint32_t unit_offset(std::uint32_t r, std::uint32_t u, std::uint32_t rows) {
        return (u / 8) * rows * 128 + r * 128 + (((u % 8) ^ (r % 8)) << 4);
    }

    // ---- Q --------------------------------------------------------------------

    // M row m = i * H + h; rows past the group are zero.
    __device__ __forceinline__ static void load_q(const SparseMlaInputs& in, const Group& grp, std::uint8_t* q_smem, int ct) {
        constexpr int kUnits = 64 * kDim / 8;
        constexpr int kPerThread = kUnits / 256;
        uint4 raw[kPerThread];
        #pragma unroll
        for (int k = 0; k < kPerThread; ++k) {
            const int u = ct + 256 * k;
            const int m = u / 64;
            const int i = m / H;
            const int h = m % H;
            raw[k] = make_uint4(0, 0, 0, 0);
            if (i < static_cast<int>(grp.rows) && m < R * H) {
                const auto* q = in.q.row(grp.row0 + i) + h * kDim;
                raw[k] = *reinterpret_cast<const uint4*>(q + 8 * (u % 64));
            }
        }
        #pragma unroll
        for (int k = 0; k < kPerThread; ++k) {
            const int u = ct + 256 * k;
            const int m = u / 64;
            uint4 v = raw[k];
            if constexpr (T == mma::Type::f16) {
                auto cv = [](unsigned x) { return pack_half2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u)); };
                v = make_uint4(cv(v.x), cv(v.y), cv(v.z), cv(v.w));
            }
            *reinterpret_cast<uint4*>(q_smem + unit_offset(m, u % 64, 64)) = v;
        }
    }

    // ---- producer ---------------------------------------------------------------

    // This CTA's union slot in the workspace (one CTA per SM).
    __device__ __forceinline__ static std::uint32_t* union_slot(const Arguments& args) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (smid >= kSmSlots) __trap();
        return args.unions + static_cast<std::size_t>(smid) * kMaxUnion;
    }

    // Union of the group's top-k lists, owner-major (row 0's list in order,
    // then each later row's positions absent from earlier lists). Entry:
    // position (low 24 bits) | row mask << 24. Dedup goes through a hash table
    // in `scratch` (tile stage 1, not yet in use): every element inserts its
    // position and ORs its row bit; an element is its position's owner when
    // its row is the lowest bit of the mask. Thread t owns elements
    // [E t, E t + E) of the row-major element order, so one block scan ranks
    // the owners. Returns the union size.
    __device__ __forceinline__ static std::uint32_t build_union(const Arguments& args, const SparseMlaInputs& in,
                                                                const Group& grp, std::uint32_t* out,
                                                                std::uint32_t* scan, std::uint8_t* scratch) {
        [[maybe_unused]] int tc = 200;
        constexpr int kProdWarps = kProducerThreads / 32;  // 8 warps
        constexpr std::uint32_t kEnd = 0xffffffffu;
        const int pt = threadIdx.x - 2 * kWarpgroup;
        const int lane = pt & 31;
        const int warp = pt >> 5;
        const std::uint32_t active_rows = grp.rows;

        if (active_rows == 0) return 0u;
        if (active_rows == 1) {
            const std::int32_t raw_cnt = static_cast<std::int32_t>(load_global(in.topk_counts + grp.row0));
            const std::uint32_t cnt =
                raw_cnt > 0 ? min_u32(static_cast<std::uint32_t>(raw_cnt), kSparseMlaTopK) : 0u;
            const std::uint32_t* src = in.topk_positions.row(grp.row0);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const std::uint32_t i = static_cast<std::uint32_t>(pt + p * kProducerThreads);
                if (i < cnt) out[i] = (load_global(src + i) & 0xffffffu) | (1u << 24);
            }
            __threadfence_block();
            named_barrier(kBarProducer, kProducerThreads);
            return cnt;
        }

        // Lists in scratch (R * 512 * 4B <= 16 KiB inside tile stage 1), padded with kEnd.
        auto* lists = reinterpret_cast<std::uint32_t*>(scratch);
        std::uint32_t cnt0 = 0;
        for (std::uint32_t r = 0; r < active_rows; ++r) {
            const std::int32_t raw_cnt = static_cast<std::int32_t>(load_global(in.topk_counts + grp.row0 + r));
            const std::uint32_t cnt =
                raw_cnt > 0 ? min_u32(static_cast<std::uint32_t>(raw_cnt), kSparseMlaTopK) : 0u;
            if (r == 0) cnt0 = cnt;
            const std::uint32_t* src = in.topk_positions.row(grp.row0 + r);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const std::uint32_t i = static_cast<std::uint32_t>(pt + p * kProducerThreads);
                lists[r * kSparseMlaTopK + i] = i < cnt ? load_global(src + i) : kEnd;
            }
        }
        named_barrier(kBarProducer, kProducerThreads);
        ROWS_TRACE(2, tc, 40, 0);

        // Row 0 owns all its valid keys directly at out[0..cnt0) (no scan/barrier).
        // Fast same-index short-circuit skips 9-step binary search on consecutive prefill rows.
        {
            const std::uint32_t x0 = lists[pt];
            const std::uint32_t x1 = lists[pt + kProducerThreads];
            unsigned m0 = 1u;
            unsigned m1 = 1u;
            for (std::uint32_t k = 1; k < active_rows; ++k) {
                const std::uint32_t* other = lists + k * kSparseMlaTopK;
                const bool hit0 = (other[pt] == x0);
                const bool hit1 = (other[pt + kProducerThreads] == x1);
                if (hit0) m0 |= (1u << k);
                if (hit1) m1 |= (1u << k);
                if (!__all_sync(0xffffffffu, hit0 && hit1)) {
                    std::uint32_t c0 = 0, c1 = 0;
                    #pragma unroll
                    for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                        c0 += other[c0 + step - 1] < x0 ? step : 0;
                        c1 += other[c1 + step - 1] < x1 ? step : 0;
                    }
                    if (!hit0 && other[c0] == x0) m0 |= (1u << k);
                    if (!hit1 && other[c1] == x1) m1 |= (1u << k);
                }
            }
            if (static_cast<std::uint32_t>(pt) < cnt0) out[pt] = (x0 & 0xffffffu) | (m0 << 24);
            if (static_cast<std::uint32_t>(pt + kProducerThreads) < cnt0) {
                out[pt + kProducerThreads] = (x1 & 0xffffffu) | (m1 << 24);
            }
        }

        // Separate per-row scan slots inside scratch past the R lists avoid a second barrier per row.
        auto* row_scans = lists + R * kSparseMlaTopK;
        std::uint32_t total = cnt0;
        for (std::uint32_t r = 1; r < active_rows; ++r) {
            const std::uint32_t* mine_list = lists + r * kSparseMlaTopK;
            const std::uint32_t x0 = mine_list[pt];
            const std::uint32_t x1 = mine_list[pt + kProducerThreads];
            unsigned m0 = 1u << r;
            unsigned m1 = 1u << r;
            bool drop0 = (x0 == kEnd);
            bool drop1 = (x1 == kEnd);

            for (std::uint32_t k = 0; k < r; ++k) {
                if (__all_sync(0xffffffffu, drop0 && drop1)) break;
                const std::uint32_t* other = lists + k * kSparseMlaTopK;
                if (!drop0 && other[pt] == x0) drop0 = true;
                if (!drop1 && other[pt + kProducerThreads] == x1) drop1 = true;
                if (__all_sync(0xffffffffu, drop0 && drop1)) break;
                std::uint32_t c0 = 0, c1 = 0;
                #pragma unroll
                for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                    c0 += other[c0 + step - 1] < x0 ? step : 0;
                    c1 += other[c1 + step - 1] < x1 ? step : 0;
                }
                if (!drop0 && other[c0] == x0) drop0 = true;
                if (!drop1 && other[c1] == x1) drop1 = true;
            }
            if (!__all_sync(0xffffffffu, drop0 && drop1)) {
                for (std::uint32_t k = r + 1; k < active_rows; ++k) {
                    const std::uint32_t* other = lists + k * kSparseMlaTopK;
                    const bool hit0 = (!drop0 && other[pt] == x0);
                    const bool hit1 = (!drop1 && other[pt + kProducerThreads] == x1);
                    if (hit0) m0 |= (1u << k);
                    if (hit1) m1 |= (1u << k);
                    if (!__all_sync(0xffffffffu, (drop0 || hit0) && (drop1 || hit1))) {
                        std::uint32_t c0 = 0, c1 = 0;
                        #pragma unroll
                        for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                            c0 += other[c0 + step - 1] < x0 ? step : 0;
                            c1 += other[c1 + step - 1] < x1 ? step : 0;
                        }
                        if (!drop0 && !hit0 && other[c0] == x0) m0 |= (1u << k);
                        if (!drop1 && !hit1 && other[c1] == x1) m1 |= (1u << k);
                    }
                }
            }

            const std::uint32_t mine = static_cast<std::uint32_t>(!drop0) + static_cast<std::uint32_t>(!drop1);
            std::uint32_t incl = mine;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, incl, d);
                if (lane >= d) incl += v;
            }
            std::uint32_t* rscan = row_scans + r * kProdWarps;
            if (lane == 31) rscan[warp] = incl;
            named_barrier(kBarProducer, kProducerThreads);

            std::uint32_t base = 0, row_total = 0;
            #pragma unroll
            for (int w = 0; w < kProdWarps; ++w) {
                const std::uint32_t c = rscan[w];
                if (w < warp) base += c;
                row_total += c;
            }
            std::uint32_t at = total + base + incl - mine;
            if (!drop0) out[at++] = (x0 & 0xffffffu) | (m0 << 24);
            if (!drop1) out[at] = (x1 & 0xffffffu) | (m1 << 24);
            total += row_total;
        }
        (void)scan;
        __threadfence_block();
        named_barrier(kBarProducer, kProducerThreads);
        return total;
    }

    // Dual producer warpgroups (8 warps): warp w owns key slots [8 w, 8 w + 8)
    // of every 64-key block. Lane l < 8 resolves slot 8 w + l ahead; all 32
    // lanes gather channels [16 l, 16 l + 16) straight into registers (4-key
    // halves) and decode them with shared scale computation into the tile.
    struct KeyRef {
        const std::uint8_t* data;
        const std::uint8_t* scales;
        unsigned meta;  // bit 0 valid, bit 1 long, bits 8.. row mask
    };

    __device__ __forceinline__ static void producer(const Arguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const int pt = threadIdx.x - 2 * kWarpgroup;
        const int warp = pt >> 5;
        const int lane = pt & 31;
        const std::uint32_t smem_base = shared_address(smem);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        auto* scan = reinterpret_cast<std::uint32_t*>(smem + kScanOffset);
        auto* meta = reinterpret_cast<std::uint32_t*>(smem + kMetaOffset);
        auto* su_smem = reinterpret_cast<SwaUnion<R>*>(smem + kSwaUnionOffset);
        [[maybe_unused]] int tc = 0;
        ROWS_TRACE(2, tc, 0, 0);

        if (pt == 0) *su_smem = swa_union<R>(in, grp);
        named_barrier(kBarProducer, kProducerThreads);
        const std::uint32_t ns = su_smem->count();
        const bool has_long = request_has_long_kv(in, grp.request);
        const bool overlap_union = (!Debug) && has_long && (ns > kBlock);
        std::uint32_t nu = 0;
        std::uint32_t* unions = has_long ? union_slot(args) : nullptr;
        std::uint32_t total = ns;
        std::uint32_t blocks = 1;
        if (!overlap_union) {
            if (has_long) {
                nu = build_union(args, in, grp, unions, scan, smem + kTileOffset + kTileBytes);
            }
            ROWS_TRACE(2, tc, 1, nu);
            total = ns + nu;
            blocks = total == 0 ? 1u : (total + kBlock - 1) / kBlock;
            if (pt == 0) {
                meta[0] = total;
                meta[1] = nu;
            }
        }

        const std::uint32_t* page_ids = has_long ? in.pages.requests[grp.request].page_ids : nullptr;
        const std::uint32_t page_count = has_long ? in.pages.requests[grp.request].page_count : 0u;
        const std::uint32_t rows_per_page =
            has_long ? (in.pages.tokens_per_page / (in.long_kv == SparseMlaLongKv::c2 ? 2u : 1u)) : 1u;
        const int rpp_shift = __ffs(rows_per_page) - 1;

        auto fetch_entry = [&](std::uint32_t b) {
            const std::uint32_t s = kBlock * b + 8 * warp + lane;
            return lane < 8 && s >= ns && s < total ? __ldcg(unions + (s - ns)) : 0u;
        };
        auto fetch_page = [&](std::uint32_t b, std::uint32_t entry) {
            const std::uint32_t s = kBlock * b + 8 * warp + lane;
            if (lane < 8 && s >= ns && s < total) {
                const std::uint32_t pos = entry & 0xffffffu;
                const std::uint32_t p_idx = pos >> rpp_shift;
                if (p_idx < page_count) {
                    return page_ids[p_idx];
                }
                return 0xffffffffu;
            }
            return 0u;
        };
        auto resolve = [&](std::uint32_t b, std::uint32_t entry, std::uint32_t page) {
            KeyRef r{nullptr, nullptr, 0};
            const std::uint32_t s = kBlock * b + 8 * warp + lane;
            if (lane >= 8 || s >= total) return r;
            if (s < ns) {
                const std::uint32_t su_hist = su_smem->history();
                unsigned mask = 0;
                if (s < su_hist) {
                    const std::uint32_t q = su_smem->hb + s;
                    const auto history = in.swa_history[grp.request].ring;
                    const auto row = history.row(history.layout.slot_for_position(q));
                    r.data = row.data;
                    r.scales = row.scales;
                    #pragma unroll
                    for (int i = 0; i < R; ++i) mask |= static_cast<unsigned>(q >= su_smem->row_hb[i]) << i;
                } else {
                    const std::uint32_t q = su_smem->cb + (s - su_hist);
                    const auto current = in.swa_current[grp.request].ring;
                    const auto row = current.row(current.layout.slot_for_position(q));
                    r.data = row.data;
                    r.scales = row.scales;
                    #pragma unroll
                    for (int i = 0; i < R; ++i)
                        mask |= static_cast<unsigned>(q >= su_smem->row_cb[i] && q < su_smem->row_ce[i]) << i;
                }
                r.meta = 1u | (mask << 8);
            } else {
                if (page < in.latent.num_pages) {
                    const std::uint32_t pos = entry & 0xffffffu;
                    const auto row = in.latent.page(page).row(pos & (rows_per_page - 1u));
                    r.data = row.data;
                    r.scales = row.scales;
                    r.meta = 3u | ((entry >> 24) << 8);
                }
            }
            return r;
        };

        struct Raw {
            uint4 x;
            unsigned e;
        };
        auto load_kind = [&](auto long_tag, const std::uint8_t* data, const std::uint8_t* scales) {
            constexpr bool kLong = decltype(long_tag)::value;
            Raw r{make_uint4(0, 0, 0, 0), 0u};
            if (DEEPSEEK_V41_ROWS_ABLATE & 1) return r;
            if constexpr (!kLong) {
                r.x = *(reinterpret_cast<const uint4*>(data) + lane);
                r.e = scales[lane >> 1];
            } else {
                const uint2 v = *(reinterpret_cast<const uint2*>(data) + lane);
                r.x.x = v.x;
                r.x.y = v.y;
                r.e = scales[lane];
            }
            return r;
        };
        auto load = [&](const KeyRef& t, int u) {
            const unsigned m = __shfl_sync(0xffffffffu, t.meta, u);
            const auto data = reinterpret_cast<const std::uint8_t*>(
                __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(t.data), u));
            const auto scales = reinterpret_cast<const std::uint8_t*>(
                __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(t.scales), u));
            Raw r{make_uint4(0, 0, 0, 0), 0u};
            if (m & 1u) r = (m & 2u) ? load_kind(std::true_type{}, data, scales) : load_kind(std::false_type{}, data, scales);
            return r;
        };
        auto load_quarter = [&](const KeyRef& t, Raw (&ring)[4], int slot, int q) {
            const unsigned v8 = __ballot_sync(0xffffffffu, lane < 8 && (t.meta & 1u)) & 0xffu;
            const unsigned l8 = __ballot_sync(0xffffffffu, lane < 8 && (t.meta & 2u)) & 0xffu;
            const unsigned v2 = (v8 >> (2 * q)) & 0x3u, l2 = (l8 >> (2 * q)) & 0x3u;
            if (v2 == 0x3u && (l2 == 0 || l2 == 0x3u)) {
                const std::uint8_t* data[2];
                const std::uint8_t* scales[2];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    data[u] = reinterpret_cast<const std::uint8_t*>(
                        __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(t.data), 2 * q + u));
                    scales[u] = reinterpret_cast<const std::uint8_t*>(
                        __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(t.scales), 2 * q + u));
                }
                if (l2) {
                    ring[2 * slot + 0] = load_kind(std::true_type{}, data[0], scales[0]);
                    ring[2 * slot + 1] = load_kind(std::true_type{}, data[1], scales[1]);
                } else {
                    ring[2 * slot + 0] = load_kind(std::false_type{}, data[0], scales[0]);
                    ring[2 * slot + 1] = load_kind(std::false_type{}, data[1], scales[1]);
                }
            } else {
                ring[2 * slot + 0] = load(t, 2 * q + 0);
                ring[2 * slot + 1] = load(t, 2 * q + 1);
            }
        };
        auto decode_kind = [&](auto long_tag, const Raw& r, unsigned (&d)[8], int swap) {
            constexpr bool kLong = decltype(long_tag)::value;
            unsigned lo[4], hi[4];
            if constexpr (!kLong) {
                decode_swa_pair<T>(r.x, r.e, lo, hi);
            } else {
                decode_long_pair<Codec>(r.x.x, r.x.y, r.e, lo, hi);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d[i] = swap ? hi[i] : lo[i];
                d[4 + i] = swap ? lo[i] : hi[i];
            }
        };

        const int swap = (lane >> 2) & 1;
        const int unit_a = (2 * lane + swap) & 7;
        const int unit_b = (2 * lane + 1 - swap) & 7;
        auto st4 = [](std::uint32_t addr, const unsigned (&v)[4]) {
            if (DEEPSEEK_V41_ROWS_ABLATE & 16) return;
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(addr),
                         "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
        };

        std::uint32_t b_start = 0;
        if (overlap_union) {
            // publish SWA block 0 (stage 0) FIRST so WG0+WG1 start QK+softmax+PV immediately
            // while Producer runs build_union in tile stage 1 in parallel!
            const KeyRef swa0 = resolve(0, 0u, 0u);
            Raw r0[4];
            load_quarter(swa0, r0, 0, 0);
            load_quarter(swa0, r0, 1, 1);
            const std::uint32_t tile_base0 =
                smem_base + kTileOffset + (lane >> 2) * (kBlock * 128) + 8 * warp * 128;
            const unsigned key_meta0 = __shfl_sync(0xffffffffu, swa0.meta, lane & 7);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int slot = q & 1;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int u = 2 * q + i;
                    const Raw& r = r0[2 * slot + i];
                    const std::uint32_t row = tile_base0 + static_cast<std::uint32_t>(u * 128);
                    const std::uint32_t addr_a = row + ((unit_a ^ (u & 7)) << 4);
                    const std::uint32_t addr_b = row + ((unit_b ^ (u & 7)) << 4);
                    unsigned out[4];
                    if constexpr (T == mma::Type::f16) {
                        const unsigned h = __half_as_ushort(__float2half_rn(__uint_as_float(r.e << 23)));
                        const unsigned s = h * 0x00010001u;
                        unsigned a[2], b2[2];
                        mxfp8_swa::decode_f16(swap ? r.x.z : r.x.x, s, a);
                        mxfp8_swa::decode_f16(swap ? r.x.w : r.x.y, s, b2);
                        out[0] = a[0]; out[1] = a[1]; out[2] = b2[0]; out[3] = b2[1];
                        st4(addr_a, out);
                        mxfp8_swa::decode_f16(swap ? r.x.x : r.x.z, s, a);
                        mxfp8_swa::decode_f16(swap ? r.x.y : r.x.w, s, b2);
                        out[0] = a[0]; out[1] = a[1]; out[2] = b2[0]; out[3] = b2[1];
                        st4(addr_b, out);
                    } else {
                        const unsigned s = mxfp8_swa::scale_bf16x2(r.e);
                        unsigned a[2], b2[2];
                        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(swap ? r.x.z : r.x.x, s, a);
                        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(swap ? r.x.w : r.x.y, s, b2);
                        out[0] = a[0]; out[1] = a[1]; out[2] = b2[0]; out[3] = b2[1];
                        st4(addr_a, out);
                        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(swap ? r.x.x : r.x.z, s, a);
                        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(swap ? r.x.y : r.x.w, s, b2);
                        out[0] = a[0]; out[1] = a[1]; out[2] = b2[0]; out[3] = b2[1];
                        st4(addr_b, out);
                    }
                }
                if (q < 2) load_quarter(swa0, r0, slot, q + 2);
            }
            if (lane < 8) smem[kMaskOffset + 8 * warp + lane] = static_cast<std::uint8_t>(key_meta0 >> 8);
            if (pt == 0) meta[0] = 0xffffffffu;  // sentinel: blocks >= 2, true total published before full[1]
            fence_proxy_async_shared();
            mbarrier_arrive(full + 0);

            // Build top-k union in tile stage 1 while WG0+WG1 process SWA block 0.
            nu = build_union(args, in, grp, unions, scan, smem + kTileOffset + kTileBytes);
            ROWS_TRACE(2, tc, 1, nu);
            total = ns + nu;
            blocks = (total + kBlock - 1) / kBlock;
            if (pt == 0) {
                meta[0] = total;
                meta[1] = nu;
            }
            b_start = 1;
        }

        // Compact 2-key-ahead ring[4] (20 regs) with 2-block-ahead metadata pipeline (0 spills in 80 regs).
        std::uint32_t e0 = nu ? fetch_entry(b_start) : 0u;
        std::uint32_t e1 = nu ? fetch_entry(b_start + 1) : 0u;
        std::uint32_t entry_b2 = nu ? fetch_entry(b_start + 2) : 0u;
        std::uint32_t p0 = nu ? fetch_page(b_start, e0) : 0u;
        std::uint32_t p1 = nu ? fetch_page(b_start + 1, e1) : 0u;
        KeyRef cur = resolve(b_start, e0, p0);
        KeyRef next = resolve(b_start + 1, e1, p1);
        Raw ring[4];
        load_quarter(cur, ring, 0, 0);
        load_quarter(cur, ring, 1, 1);

        for (std::uint32_t b = b_start; b < blocks; ++b) {
            const int stage = b & 1;
            const std::uint32_t page_b2 = nu ? fetch_page(b + 2, entry_b2) : 0u;
            if (b >= 2) wait_phase(empty + stage, ((b >> 1) - 1) & 1);
            ROWS_TRACE(2, tc, 2, b);
            const std::uint32_t tile_base =
                smem_base + kTileOffset + stage * kTileBytes + (lane >> 2) * (kBlock * 128) + 8 * warp * 128;
            const unsigned key_meta = __shfl_sync(0xffffffffu, cur.meta, lane & 7);
            const unsigned v8 = __ballot_sync(0xffffffffu, lane < 8 && (key_meta & 1u)) & 0xffu;
            const unsigned l8 = __ballot_sync(0xffffffffu, lane < 8 && (key_meta & 2u)) & 0xffu;
            // Decode and store each 8-channel half sequentially so only 4 output
            // registers stay live at a time (eliminates producer spills in 80 regs).
            auto decode_store_kind = [&](auto long_tag, int u, const Raw& r) {
                constexpr bool kLong = decltype(long_tag)::value;
                const std::uint32_t row = tile_base + static_cast<std::uint32_t>(u * 128);
                const std::uint32_t addr_a = row + ((unit_a ^ (u & 7)) << 4);
                const std::uint32_t addr_b = row + ((unit_b ^ (u & 7)) << 4);
                unsigned out[4];
                if constexpr (!kLong) {
                    if constexpr (T == mma::Type::f16) {
                        const unsigned h = __half_as_ushort(__float2half_rn(__uint_as_float(r.e << 23)));
                        const unsigned s = h * 0x00010001u;
                        unsigned a[2], b2[2];
                        mxfp8_swa::decode_f16(swap ? r.x.z : r.x.x, s, a);
                        mxfp8_swa::decode_f16(swap ? r.x.w : r.x.y, s, b2);
                        out[0] = a[0]; out[1] = a[1]; out[2] = b2[0]; out[3] = b2[1];
                        st4(addr_a, out);
                        mxfp8_swa::decode_f16(swap ? r.x.x : r.x.z, s, a);
                        mxfp8_swa::decode_f16(swap ? r.x.y : r.x.w, s, b2);
                        out[0] = a[0]; out[1] = a[1]; out[2] = b2[0]; out[3] = b2[1];
                        st4(addr_b, out);
                    } else {
                        const unsigned s = mxfp8_swa::scale_bf16x2(r.e);
                        unsigned a[2], b2[2];
                        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(swap ? r.x.z : r.x.x, s, a);
                        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(swap ? r.x.w : r.x.y, s, b2);
                        out[0] = a[0]; out[1] = a[1]; out[2] = b2[0]; out[3] = b2[1];
                        st4(addr_a, out);
                        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(swap ? r.x.x : r.x.z, s, a);
                        mxfp8_swa::decode_bf16<nvfp4_kv::codec::Mix::fma>(swap ? r.x.y : r.x.w, s, b2);
                        out[0] = a[0]; out[1] = a[1]; out[2] = b2[0]; out[3] = b2[1];
                        st4(addr_b, out);
                    }
                } else {
                    namespace cd = nvfp4_kv::codec;
                    const unsigned s16 = e4m3_scale_half2(r.e);
                    if constexpr (Codec == LongCodecId::b1) {
                        const unsigned s = hmul2(s16, 0x54005400u);
                        cd::decode_b1<cd::Mix::fma>(swap ? r.x.y : r.x.x, s, s, out);
                        st4(addr_a, out);
                        cd::decode_b1<cd::Mix::fma>(swap ? r.x.x : r.x.y, s, s, out);
                        st4(addr_b, out);
                    } else {
                        unsigned lo[4], hi[4];
                        decode_long_pair<Codec>(r.x.x, r.x.y, r.e, lo, hi);
                        st4(addr_a, swap ? hi : lo);
                        st4(addr_b, swap ? lo : hi);
                    }
                }
            };
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int slot = q & 1;
                const unsigned v2 = (v8 >> (2 * q)) & 0x3u, l2 = (l8 >> (2 * q)) & 0x3u;
                if (v2 == 0x3u && l2 == 0x3u) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) decode_store_kind(std::true_type{}, 2 * q + i, ring[2 * slot + i]);
                } else if (v2 == 0x3u && l2 == 0) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) decode_store_kind(std::false_type{}, 2 * q + i, ring[2 * slot + i]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int u = 2 * q + i;
                        if ((v8 >> u) & 1u) {
                            if ((l8 >> u) & 1u) decode_store_kind(std::true_type{}, u, ring[2 * slot + i]);
                            else decode_store_kind(std::false_type{}, u, ring[2 * slot + i]);
                        } else {
                            const unsigned z[4] = {0u, 0u, 0u, 0u};
                            const std::uint32_t row = tile_base + static_cast<std::uint32_t>(u * 128);
                            st4(row + ((unit_a ^ (u & 7)) << 4), z);
                            st4(row + ((unit_b ^ (u & 7)) << 4), z);
                        }
                    }
                }
                if (q < 2) load_quarter(cur, ring, slot, q + 2);
                else load_quarter(next, ring, slot, q - 2);
            }
            if (lane < 8) smem[kMaskOffset + stage * kBlock + 8 * warp + lane] = static_cast<std::uint8_t>(key_meta >> 8);
            fence_proxy_async_shared();
            mbarrier_arrive(full + stage);
            ROWS_TRACE(2, tc, 3, b);
            cur = next;
            next = resolve(b + 2, entry_b2, page_b2);
            entry_b2 = nu ? fetch_entry(b + 3) : 0u;
        }
    }


    // ---- consumers ----------------------------------------------------------------

    __device__ __forceinline__ static float row_sink2(const SparseMlaInputs& in, int m) { return in.sink[m % H] * kLog2e; }

    // Debug: raw logits in the reference's canonical key order.
    __device__ __forceinline__ static void debug_logits(const Arguments& args, const Group& grp, const SwaUnion<R>& su,
                                        const std::uint32_t* unions, std::uint32_t nu_total, std::uint32_t block,
                                        const Acc64& s, int warp, int g, int t) {
        const auto& in = args.in;
        const std::uint32_t ns = su.count();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int m = 16 * warp + g + 8 * (q / 2);
                const int i = m / H;
                const int n = 8 * j + 2 * t + (q & 1);
                if (i >= static_cast<int>(grp.rows) || m >= R * H) continue;
                const std::uint32_t sidx = kBlock * block + n;
                std::uint32_t canonical = 0xffffffffu;
                if (sidx < ns) {
                    const auto keys = swa_keys(in.mode, grp.position0 + i, grp.span, in.swa_history[grp.request].history);
                    std::uint32_t qpos;
                    if (sidx < su.history()) {
                        qpos = su.hb + sidx;
                        if (qpos >= keys.history_begin && qpos < keys.history_end) canonical = qpos - keys.history_begin;
                    } else {
                        qpos = su.cb + (sidx - su.history());
                        if (qpos >= keys.current_begin && qpos < keys.current_end) {
                            canonical = keys.history_count() + (qpos - keys.current_begin);
                        }
                    }
                } else {
                    const std::uint32_t row = grp.row0 + i;
                    const std::uint32_t count = topk_count(in, row);
                    if (sidx - ns < nu_total) {
                        const std::uint32_t pos = unions[sidx - ns] & 0xffffffu;
                        const std::uint32_t* list = in.topk_positions.row(row);
                        std::uint32_t lo = 0, hi = count;
                        while (lo < hi) {
                            const std::uint32_t mid = (lo + hi) / 2;
                            if (list[mid] < pos) lo = mid + 1;
                            else hi = mid;
                        }
                        if (lo < count && list[lo] == pos) {
                            const auto keys = swa_keys(in.mode, grp.position0 + i, grp.span, in.swa_history[grp.request].history);
                            canonical = keys.count() + lo;
                        }
                    }
                }
                if (canonical != 0xffffffffu) {
                    args.debug_logits[(static_cast<std::size_t>(grp.row0 + i) * H + m % H) * kSparseMlaMaxKeys + canonical] =
                        s.v[4 * j + q] * kSoftmaxScale;
                }
            }
        }
    }

    // act_quant of one row's 256 dims held as acc pairs; inverse RoPE for dims >= 448.
    // For CtxForm::bf16_raw: stages through dead Q SMEM (32 KiB/WG, XOR-swizzled, 0 bank conflicts)
    // and streams 100% coalesced 512B uint4 (STG.E.128) writes per M-row.
    template <int Wg>
    __device__ __forceinline__ static void epilogue(const Arguments& args, const Group& grp,
                                    std::uint8_t* smem, const Acc256& o, float inv0,
                                    float inv1, int warp, int g, int t) {
        const auto& in = args.in;
        constexpr int wg = Wg;
        constexpr std::size_t width = static_cast<std::size_t>(H) * kDim;
        if constexpr (Ctx == CtxForm::bf16_raw) {
            auto* epi_smem = smem + kQOffset + wg * (64 * 256 * 2);
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int m = 16 * warp + g + 8 * hh;
                const int i = m / H;
                const bool valid = i < static_cast<int>(grp.rows) && m < R * H;
                const float inv = hh ? inv1 : inv0;
                if (!valid) continue;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    #pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int j = 4 * q + jj;
                        unsigned packed;
                        if constexpr (wg == 1) {
                            const int d = 256 + 8 * j + 2 * t;
                            if (d >= kRopeBegin) {
                                const float* rope = in.rope.row(grp.position0 + i);
                                const float x = __bfloat162float(__float2bfloat16_rn(o.v[4 * j + 2 * hh] * inv));
                                const float y = __bfloat162float(__float2bfloat16_rn(o.v[4 * j + 2 * hh + 1] * inv));
                                const int pair = (d - kRopeBegin) / 2;
                                const float c = __ldg(rope + pair);
                                const float sn = __ldg(rope + kRopePairs + pair);
                                packed = pack_bf162(fmaf(y, sn, x * c), fmaf(-x, sn, y * c));
                            } else {
                                packed = pack_bf162(o.v[4 * j + 2 * hh] * inv, o.v[4 * j + 2 * hh + 1] * inv);
                            }
                        } else {
                            packed = pack_bf162(o.v[4 * j + 2 * hh] * inv, o.v[4 * j + 2 * hh + 1] * inv);
                        }
                        const int swiz_u = j ^ (m & 31);
                        *reinterpret_cast<unsigned*>(epi_smem + (m * 512) + (swiz_u << 4) + (t << 2)) = packed;
                    }
                }
            }
            named_barrier(wg == 0 ? kBarEpi0 : kBarEpi1, kWarpgroup);
            const int lane = (g << 2) + t;  // 0..31
            if (args.out.fp8_blk128) {
                const bool write_bf16 = (args.out.ctx_bf16.data != nullptr);
                // Keep non-unrolled so RowsS16 SASS/I-cache stays compact with 0 stack spills
                // and direct LDS.128 shared-memory loads!
                #pragma unroll 1
                for (int r = 0; r < 16; ++r) {
                    const int m = warp * 16 + r;
                    const int i = m / H;
                    if (i >= static_cast<int>(grp.rows) || m >= R * H) break;
                    const int head = m % H;
                    const std::uint32_t row = grp.row0 + i;
                    const int swiz_u = lane ^ (m & 31);
                    const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
                    const std::uint32_t head_base = static_cast<std::uint32_t>(head) * kDim + 256u * wg;
                    if (write_bf16) {
                        reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + head_base)[lane] = v;
                    }
                    quant_store_k128_from_bf16_u4(
                        v, args.out, row, width, head_base + static_cast<std::uint32_t>(lane) * 8u, lane);
                }
                return;
            }
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int m = warp * 16 + r;
                const int i = m / H;
                if (i >= static_cast<int>(grp.rows) || m >= R * H) continue;
                const int head = m % H;
                const std::uint32_t row = grp.row0 + i;
                const int swiz_u = lane ^ (m & 31);
                const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
                reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + static_cast<std::size_t>(head) * kDim + 256 * wg)[lane] = v;
            }
            return;
        } else {
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = 16 * warp + g + 8 * hh;
            const int i = m / H;
            const int head = m % H;
            const bool valid = i < static_cast<int>(grp.rows) && m < R * H;
            const float inv = hh ? inv1 : inv0;
            const float* rope = in.rope.row(grp.position0 + (valid ? i : 0));
            const std::uint32_t row = grp.row0 + i;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                float v[8];
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = 4 * q + jj;
                    float x = __bfloat162float(__float2bfloat16_rn(o.v[4 * j + 2 * hh] * inv));
                    float y = __bfloat162float(__float2bfloat16_rn(o.v[4 * j + 2 * hh + 1] * inv));
                    const int d = 256 * wg + 8 * j + 2 * t;
                    if (d >= kRopeBegin) {
                        const int pair = (d - kRopeBegin) / 2;
                        const float c = rope[pair];
                        const float sn = rope[kRopePairs + pair];
                        const float x2 = __bfloat162float(__float2bfloat16_rn(fmaf(y, sn, x * c)));
                        const float y2 = __bfloat162float(__float2bfloat16_rn(fmaf(-x, sn, y * c)));
                        x = x2;
                        y = y2;
                    }
                    v[2 * jj] = x;
                    v[2 * jj + 1] = y;
                }
                float amax = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(v[k]));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const int exponent = ue8m0_exponent(amax);
                const float inverse = __uint_as_float(static_cast<unsigned>(254 - exponent) << 23);
                const float scale = __uint_as_float(static_cast<unsigned>(exponent) << 23);
                if (!valid) continue;
                const std::size_t k0 = static_cast<std::size_t>(head) * kDim + 256 * wg + 32 * q;
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const std::size_t col = k0 + 8 * jj + 2 * t;
                    const unsigned short code = static_cast<unsigned short>(
                        __nv_cvt_float2_to_fp8x2(make_float2(v[2 * jj] * inverse, v[2 * jj + 1] * inverse), __NV_SATFINITE,
                                                 __NV_E4M3));
                    if constexpr (Ctx != CtxForm::bf16) {
                        *reinterpret_cast<unsigned short*>(args.out.ctx + row * width + col) = code;
                    }
                    if constexpr (Ctx != CtxForm::fp8) {
                        const unsigned h2 = cvt_e4m3x2_f16x2(code);
                        const __half2 hv = *reinterpret_cast<const __half2*>(&h2);
                        *reinterpret_cast<unsigned*>(args.out.ctx_bf16.row(row) + col) =
                            pack_bf162(__low2float(hv) * scale, __high2float(hv) * scale);
                    }
                }
                if constexpr (Ctx != CtxForm::bf16) {
                    if (t == 0) {
                        args.out.ctx_scales[((k0 / 128) * args.out.scale_rows + row) * 4 + (k0 / 32) % 4] =
                            static_cast<std::uint8_t>(exponent);
                    }
                }
            }
        }
        }
    }

    __device__ __forceinline__ static void run(const Arguments& args, std::uint32_t cap) {
        // Pointer arithmetic on the shared array (not an integer round trip)
        // keeps the shared state space visible to the compiler: STS/LDS
        // instead of generic accesses that alias the global gathers.
        extern __shared__ unsigned char raw_shared[];
        std::uint8_t* smem = raw_shared + ((1024u - (shared_address(raw_shared) & 1023u)) & 1023u);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        const auto& in = args.in;

        wait_prerequisite_grid();
        Group grp;
        if (!find_group<R, true>(in, blockIdx.x, grp, cap)) {
            allow_dependent_grid();
            return;
        }
        if (in.swa_current[grp.request].ring.block.data == nullptr &&
            in.swa_history[grp.request].ring.block.data == nullptr &&
            !request_has_long_kv(in, grp.request)) {
            allow_dependent_grid();
            zero_ctx_rows<H, kThreads>(args.out, grp.row0, grp.rows, 0, H, threadIdx.x);
            return;
        }

        // Ring (mbarrier rules):
        // full / empty, two stages: producer warpgroup -> both consumer warpgroups.
        // Rule 1 (a): every consumer warp waits every block index b in order
        // (stage b % 2, phase (b / 2) & 1). Rule 2: every thread arrives
        // itself, so each arrive releases that thread's own accesses. Each
        // producer thread arrives on full after its tile stores and its proxy
        // fence (the tile is read by SS wgmma). Each consumer thread arrives
        // on empty once per block after its last read of the stage: WG0 after
        // the row-mask bytes and its PV0 wgmma, WG1 after its PV1 wgmma. The
        // producer writes the mask bytes and the tile of block b only after
        // the empty wait that covers block b - 2. Empty needs no proxy fence:
        // the async reads of a stage are wgmma operands retired by the
        // wait_group before the arrive, and the row-mask reads are generic
        // like the producer's next stores.
        if (threadIdx.x == 0) {
            for (int s = 0; s < 2; ++s) {
                mbarrier_init(full + s, kProducerThreads);
                mbarrier_init(empty + s, 2 * kWarpgroup);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x >= 2 * kWarpgroup) {
            set_max_registers_dec<kProducerRegisters>();
            producer(args, grp, smem);
            return;
        }

        // Launch gives 128 regs/thread across 4 WGs, so both WG0 (192) and WG1 (160) increase
        // and explicitly release back to kProducerRegisters before merging at kernel exit.
        if (threadIdx.x < kWarpgroup) {
            set_max_registers_inc<kWg0Registers>();
            consumer<0>(args, grp, smem);
            set_max_registers_dec<kProducerRegisters>();
        } else {
            set_max_registers_inc<kWg1Registers>();
            consumer<1>(args, grp, smem);
            set_max_registers_dec<kProducerRegisters>();
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void consumer(const Arguments& args, const Group& grp, std::uint8_t* smem) {
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        const auto& in = args.in;
        const int ct = threadIdx.x;
        const int wt = ct % kWarpgroup;
        const int warp = wt / 32;
        const int lane = wt % 32;
        const int g = lane / 4;
        const int t = lane % 4;

        allow_dependent_grid();
        if constexpr ((DEEPSEEK_V41_ROWS_ABLATE & 64) != 0) {
            // Producer isolation: release every stage as soon as it is full.
            const auto* meta = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset);
            std::uint32_t blocks = 1;
            [[maybe_unused]] int tc = 0;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                wait_phase(full + b % 2, (b / 2) & 1);
                ROWS_TRACE(Wg, tc, 11, b);
                if (b <= 1) {
                    const std::uint32_t total = meta[0];
                    blocks = (total == 0xffffffffu) ? 2u : (total == 0 ? 1u : (total + kBlock - 1) / kBlock);
                }
                mbarrier_arrive(empty + b % 2);
            }
            return;
        }
        load_q(in, grp, smem + kQOffset, ct);
        fence_proxy_async_shared();
        named_barrier(kBarConsumers, 2 * kWarpgroup);

        Acc256 o;
        #pragma unroll
        for (int i = 0; i < 128; ++i) o.v[i] = 0.0f;
        const auto* meta = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset);
        auto* alpha_base = reinterpret_cast<float*>(smem + kAlphaOffset);
        auto* inv_buf = reinterpret_cast<float*>(smem + kInvOffset);
        const int m0 = 16 * warp + g;  // this thread's rows m0 and m0 + 8

        std::uint32_t blocks = 1;
        [[maybe_unused]] int tc = 0;
        ROWS_TRACE(Wg, tc, 10, 0);
        if constexpr (Wg == 0) {
            const SwaUnion<R> su = Debug ? swa_union<R>(in, grp) : SwaUnion<R>{};
            float m_run[2] = {-INFINITY, -INFINITY};
            float l_run[2] = {0.0f, 0.0f};
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int stage = b & 1;
                wait_phase(full + stage, (b >> 1) & 1);
                ROWS_TRACE(0, tc, 11, b);
                if (b <= 1) {
                    const std::uint32_t total = meta[0];
                    blocks = (total == 0xffffffffu) ? 2u : (total == 0 ? 1u : (total + kBlock - 1) / kBlock);
                }
                const std::uint8_t* tile = smem + kTileOffset + stage * kTileBytes;
                Acc64 s;
                const auto q_desc = kmajor(smem + kQOffset);
                const auto k_desc = kmajor(tile);
                wgmma::fence();
                #pragma unroll
                for (int kc = 0; kc < ((DEEPSEEK_V41_ROWS_ABLATE & 2) ? 1 : 8); ++kc) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const auto a = advance(q_desc, kc * 64 * 128 + ks * 32);
                        const auto bdesc = advance(k_desc, kc * kBlock * 128 + ks * 32);
                        if (kc == 0 && ks == 0) Mma64::template ss<wgmma::Accumulate::overwrite>(a, bdesc, s);
                        else Mma64::template ss<wgmma::Accumulate::add>(a, bdesc, s);
                    }
                }
                wgmma::commit_group();
                wgmma::wait_group<0>();
                ROWS_TRACE(0, tc, 12, b);

#ifndef DEEPSEEK_V41_ROWS_TRACE
                if constexpr (Debug) {
                    debug_logits(args, grp, su, union_slot(args), meta[1], b, s, warp, g, t);
                }
#endif

                // Row-mask bytes of this thread's key pairs (8 j + 2 t, + 1); row i of M row m is m / H.
                const auto* mask_bytes = smem + kMaskOffset + stage * kBlock;
                unsigned mk[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) mk[j] = *reinterpret_cast<const std::uint16_t*>(mask_bytes + 8 * j + 2 * t);
                const int row_bit0 = m0 < R * H ? m0 / H : 16;
                const int row_bit1 = m0 + 8 < R * H ? (m0 + 8) / H : 16;
                constexpr float scale2 = kSoftmaxScale * kLog2e;
                float mx[2] = {-INFINITY, -INFINITY};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int hh = q / 2;
                        const bool vis = (mk[j] >> (8 * (q & 1) + (hh ? row_bit1 : row_bit0))) & 1u;
                        const float sv = vis ? __fmul_rn(s.v[4 * j + q], scale2) : -INFINITY;
                        s.v[4 * j + q] = sv;
                        mx[hh] = fmaxf(mx[hh], sv);
                    }
                }
                float* alpha_buf = alpha_base + stage * 64;
                float m_use[2];
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
                    const float m_new = fmaxf(m_run[hh], mx[hh]);
                    m_use[hh] = m_new == -INFINITY ? 0.0f : m_new;
                    const float a = fast_exp2(m_run[hh] - m_use[hh]);
                    if (t == 0) alpha_buf[m0 + 8 * hh] = a;
                    m_run[hh] = m_new;
                    l_run[hh] *= a;
                }
                unsigned pa[4][4];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float p[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        p[q] = fast_exp2(s.v[4 * j + q] - m_use[q / 2]);
                        l_run[q / 2] += p[q];
                    }
                    unsigned lo, hi;
                    if constexpr (T == mma::Type::f16) {
                        lo = pack_half2(p[0], p[1]);
                        hi = pack_half2(p[2], p[3]);
                    } else {
                        lo = pack_bf162(p[0], p[1]);
                        hi = pack_bf162(p[2], p[3]);
                    }
                    pa[j / 2][2 * (j % 2)] = lo;
                    pa[j / 2][2 * (j % 2) + 1] = hi;
                }
                // Publish P[stage] and alpha[stage] BEFORE WG0 rescales its own o[0..127]
                // so WG1 wakes up and rescales/issues PV1 in parallel with WG0!
                std::uint8_t* p_smem = smem + kPOffset + stage * kPBytes;
                {
                    const int mrow = 16 * warp + (lane % 8) + 8 * ((lane / 8) % 2);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int unit = 2 * ks + lane / 16;
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                                     :: "r"(shared_address(p_smem + unit_offset(mrow, unit, 64))), "r"(pa[ks][0]),
                                        "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3])
                                     : "memory");
                    }
                }
                fence_proxy_async_shared();
                // Full barrier exchanges P_fp8[stage] (from WG0) and V_fp8_T[stage] (transposed by WG1).
                named_barrier(stage == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                ROWS_TRACE(0, tc, 13, b);

                // O[:, 0:256) += P V: reload alpha from SMEM (frees 2 regs across pa+stmatrix),
                // skip rescale per warp when alpha == 1.0, keep WGMMA one atomic WG-uniform group!
                const float a0 = alpha_buf[m0];
                const float a1 = alpha_buf[m0 + 8];
                if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= a0;
                        o.v[4 * jj + 1] *= a0;
                        o.v[4 * jj + 2] *= a1;
                        o.v[4 * jj + 3] *= a1;
                    }
                }
                const auto v_desc = mnmajor(tile);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < ((DEEPSEEK_V41_ROWS_ABLATE & 2) ? 1 : 4); ++ks) {
                    Mma256::rs(pa[ks], advance(v_desc, ks * 16 * 128), o);
                }
                wgmma::commit_group();
                wgmma::wait_group<0>();
                ROWS_TRACE(0, tc, 14, b);
                mbarrier_arrive(empty + stage);
            }
            // Publish 1 / denominator to dedicated inv_buf (no wait on WG1's last PV!).
            float inv[2];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float l = l_run[hh];
                l += __shfl_xor_sync(0xffffffffu, l, 1);
                l += __shfl_xor_sync(0xffffffffu, l, 2);
                const int m = m0 + 8 * hh;
                inv[hh] = (m_run[hh] == -INFINITY) ? 0.0f : __frcp_rn(l + exp2f(row_sink2(in, m) - m_run[hh]));
            }
            if (t == 0) {
                inv_buf[m0] = inv[0];
                inv_buf[m0 + 8] = inv[1];
            }
            bar_arrive(kBarInv, 2 * kWarpgroup);
            ROWS_TRACE(0, tc, 15, 0);
            epilogue<0>(args, grp, smem, o, inv[0], inv[1], warp, g, t);
            ROWS_TRACE(0, tc, 16, 0);
        } else {
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int stage = b & 1;
                wait_phase(full + stage, (b >> 1) & 1);
                if (b <= 1) {
                    const std::uint32_t total = meta[0];
                    blocks = (total == 0xffffffffu) ? 2u : (total == 0 ? 1u : (total + kBlock - 1) / kBlock);
                }
                const std::uint8_t* tile = smem + kTileOffset + stage * kTileBytes;
                named_barrier(stage == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                ROWS_TRACE(1, tc, 21, b);
                const float* alpha_buf = alpha_base + stage * 64;
                const float a0 = alpha_buf[m0];
                const float a1 = alpha_buf[m0 + 8];
                if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= a0;
                        o.v[4 * jj + 1] *= a0;
                        o.v[4 * jj + 2] *= a1;
                        o.v[4 * jj + 3] *= a1;
                    }
                }
                const std::uint8_t* p_smem = smem + kPOffset + stage * kPBytes;
                const auto p_desc = kmajor(p_smem);
                const auto v_desc = mnmajor(tile + 4 * kBlock * 128);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < ((DEEPSEEK_V41_ROWS_ABLATE & 2) ? 1 : 4); ++ks) {
                    Mma256::ss(advance(p_desc, ks * 32), advance(v_desc, ks * 16 * 128), o);
                }
                wgmma::commit_group();
                wgmma::wait_group<0>();
                ROWS_TRACE(1, tc, 22, b);
                mbarrier_arrive(empty + stage);
            }
            named_barrier(kBarInv, 2 * kWarpgroup);
            epilogue<1>(args, grp, smem, o, inv_buf[m0], inv_buf[m0 + 8], warp, g, t);
        }
    }
};

// Prefill Full-FP8 QK^T + FP8 PV variant (SparseMlaDomain::fp8_qk).
// Decodes SWA (already FP8 E4M3) and Long KV (NVFP4 B1) directly into 2-stage
// FP8 K tiles (128B swizzle) + 2-stage transposed FP8 V tiles (64B swizzle)
// with zero FP16 tile_v traffic and zero 1-stage serialization, executing both
// QK^T (m64n64k32) and PV (m64n128k32 x 2) on Hopper's 1,979 TFLOPS FP8 tensor
// cores while preserving exact online softmax, sink, inverse RoPE, and epilogue.
template <int Heads, int R, LongCodecId Codec, CtxForm Ctx>
struct RowsFp8Qk {
    static constexpr int H = Heads;
    static constexpr int kCtxHeads = Heads;
    static_assert(R * H <= 64 && R >= 1 && R <= 8);
    static_assert(Codec == LongCodecId::b1);
    static constexpr int kBlock = 64;
    static constexpr int kProducerWgs = 2;
    static constexpr int kProducerThreads = kProducerWgs * kWarpgroup;
    static constexpr int kThreads = (2 + kProducerWgs) * kWarpgroup;
    static constexpr int kMaxUnion = R * kSparseMlaTopK;

    // Shared memory (from a 1024-aligned base, ~171 KiB <= 227 KiB).
    // Epilogue reuses smem[0..64 KiB) (Q_fp8 + K_fp8[0]) after kBarInv.
    static constexpr int kQOffset = 0;                                    // [4 planes][64 rows][128 B] = 32 KiB
    static constexpr int kQBytes = 64 * kDim;                             // 32 KiB
    static constexpr int kKBytes = kBlock * kDim;                         // 32 KiB per stage
    static constexpr int kKOffset = kQOffset + kQBytes;                   // 2 stages = 64 KiB (128B swizzle)
    static constexpr int kVBytes = kDim * kBlock;                         // 32 KiB per stage
    static constexpr int kVOffset = kKOffset + 2 * kKBytes;               // 2 stages = 64 KiB (64B swizzle)
    static constexpr int kPBytes = 64 * kBlock;                           // 4 KiB per stage
    static constexpr int kPOffset = kVOffset + 2 * kVBytes;               // 2 stages = 8 KiB (64B swizzle)
    static constexpr int kAlphaOffset = kPOffset + 2 * kPBytes;           // 2 stages x 64 floats
    static constexpr int kInvOffset = kAlphaOffset + 2 * 64 * 4;          // 64 floats
    static constexpr int kOScaleOffset = kInvOffset + 64 * 4;             // 64 floats (WG0 running o_scale)
    static constexpr int kQScaleOffset = kOScaleOffset + 64 * 4;          // 64 floats (amax/448 * softmax * log2e)
    static constexpr int kKScaleOffset = kQScaleOffset + 64 * 4;          // 2 stages x 64 floats
    static constexpr int kMaskOffset = kKScaleOffset + 2 * 64 * 4;        // 2 stages x 64 keys
    static constexpr int kMetaOffset = kMaskOffset + 2 * kBlock;          // key count, union size
    static constexpr int kBarrierOffset = kMetaOffset + 16;               // full[2], empty[2]
    static constexpr int kScanOffset = kBarrierOffset + 32;               // 8 warp totals
    static constexpr int kSwaUnionOffset = kScanOffset + 32;              // SwaUnion<R>
    static constexpr int kSharedBytes = kSwaUnionOffset + sizeof(SwaUnion<R>) + 1024;
    static_assert(kSharedBytes <= 227 * 1024);

    static constexpr int kSmSlots = 256;
    static std::size_t workspace_bytes() { return static_cast<std::size_t>(kSmSlots) * kMaxUnion * 4; }

    static constexpr int kBarPReady0 = 1;
    static constexpr int kBarPReady1 = 2;
    static constexpr int kBarConsumers = 5;
    static constexpr int kBarProducer = 6;
    static constexpr int kBarInv = 7;

    static constexpr int kWg0Registers = 192;
    static constexpr int kWg1Registers = 160;
    static constexpr int kProducerRegisters = 80;
    static_assert(kWg0Registers + kWg1Registers + kProducerWgs * kProducerRegisters <= 4 * 128);

    using Acc256 = mma::Acc<256>;
    using BaseS16 = RowsS16<Heads, R, mma::Type::f16, Codec, Ctx, false>;

    __device__ __forceinline__ static mma::SharedDescriptor kmajor128(const void* p) {
        return wgmma::make_shared_descriptor(p, 16, 1024, wgmma::Swizzle::bytes_128);
    }
    __device__ __forceinline__ static mma::SharedDescriptor kmajor64(const void* p) {
        return wgmma::make_shared_descriptor(p, 16, 512, wgmma::Swizzle::bytes_64);
    }
    __device__ __forceinline__ static mma::SharedDescriptor advance(mma::SharedDescriptor base, std::uint32_t bytes) {
        mma::SharedDescriptor r;
        asm volatile("add.s64 %0, %1, %2;" : "=l"(r.bits) : "l"(base.bits), "l"(static_cast<std::uint64_t>(bytes >> 4)));
        return r;
    }
    __device__ __forceinline__ static std::uint32_t fp8_unit_offset(std::uint32_t r, std::uint32_t c16, std::uint32_t rows) {
        return (c16 >> 3) * rows * 128 + r * 128 + (((c16 & 7) ^ (r & 7)) << 4);
    }
    __device__ __forceinline__ static void wgmma_m64n128k32_ss_e4m3_add(
        mma::SharedDescriptor a, mma::SharedDescriptor b, float* c) {
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
            "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
            "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
            "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
            "%64, %65, p, 1, 1; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
              "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
              "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
              "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
              "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
              "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]),
              "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]),
              "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]), "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63])
            : "l"(a.bits), "l"(b.bits)
            : "memory");
    }

    // Cooperative 8-warp Q load + per-row FP8 E4M3 quantization (8 rows/warp, 16 ch/lane).
    // Issues all 16 uint4 global loads per thread in one burst before quantizing (matching RowsS16).
    __device__ __forceinline__ static void load_q_fp8(
        const SparseMlaInputs& in, const Group& grp, std::uint8_t* q_smem, float* q_scale, int ct) {
        const int warp = ct >> 5;   // 0..7
        const int lane = ct & 31;   // 0..31 -> channels [16*lane, 16*lane+16)
        constexpr float kScale2 = kSoftmaxScale * kLog2e;
        uint4 raw0[8], raw1[8];
        #pragma unroll
        for (int r_loc = 0; r_loc < 8; ++r_loc) {
            const int m = warp * 8 + r_loc;
            const int i = m / H;
            const int h = m % H;
            if (i < static_cast<int>(grp.rows) && m < R * H) {
                const auto* q = in.q.row(grp.row0 + i) + h * kDim + 16 * lane;
                raw0[r_loc] = *reinterpret_cast<const uint4*>(q);
                raw1[r_loc] = *reinterpret_cast<const uint4*>(q + 8);
            } else {
                raw0[r_loc] = make_uint4(0u, 0u, 0u, 0u);
                raw1[r_loc] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int r_loc = 0; r_loc < 8; ++r_loc) {
            const int m = warp * 8 + r_loc;
            const std::uint32_t w[8] = {
                raw0[r_loc].x, raw0[r_loc].y, raw0[r_loc].z, raw0[r_loc].w,
                raw1[r_loc].x, raw1[r_loc].y, raw1[r_loc].z, raw1[r_loc].w};
            unsigned mx2 = w[0] & 0x7fff7fffu;
            #pragma unroll
            for (int k = 1; k < 8; ++k) {
                const unsigned ak = w[k] & 0x7fff7fffu;
                asm("max.bf16x2 %0, %1, %2;" : "=r"(mx2) : "r"(mx2), "r"(ak));
            }
            float amax = fmaxf(__uint_as_float(mx2 << 16), __uint_as_float(mx2 & 0xffff0000u));
            amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(amax)));
            if (lane == 0) {
                q_scale[m] = (amax > 0.0f) ? (amax * (kScale2 / 448.0f)) : 0.0f;
            }
            uint4 q_fp8 = make_uint4(0u, 0u, 0u, 0u);
            if (amax > 0.0f) {
                const float inv = 448.0f / amax;
                auto pack4 = [&](std::uint32_t a, std::uint32_t b) __attribute__((always_inline)) -> std::uint32_t {
                    const __nv_fp8x2_storage_t c0 = __nv_cvt_float2_to_fp8x2(
                        make_float2(__fmul_rn(__uint_as_float(a << 16), inv),
                                    __fmul_rn(__uint_as_float(a & 0xffff0000u), inv)),
                        __NV_SATFINITE, __NV_E4M3);
                    const __nv_fp8x2_storage_t c1 = __nv_cvt_float2_to_fp8x2(
                        make_float2(__fmul_rn(__uint_as_float(b << 16), inv),
                                    __fmul_rn(__uint_as_float(b & 0xffff0000u), inv)),
                        __NV_SATFINITE, __NV_E4M3);
                    return static_cast<std::uint32_t>(c0) | (static_cast<std::uint32_t>(c1) << 16);
                };
                q_fp8.x = pack4(w[0], w[1]);
                q_fp8.y = pack4(w[2], w[3]);
                q_fp8.z = pack4(w[4], w[5]);
                q_fp8.w = pack4(w[6], w[7]);
            }
            *reinterpret_cast<uint4*>(q_smem + fp8_unit_offset(m, lane, 64)) = q_fp8;
        }
    }

    __device__ __forceinline__ static unsigned f16x2_pair_to_e4m3x4(unsigned sa, unsigned sb) {
        std::uint16_t c0, c1;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(c0) : "r"(sa));
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(c1) : "r"(sb));
        return static_cast<unsigned>(c0) | (static_cast<unsigned>(c1) << 16);
    }

    __device__ __forceinline__ static void quant_swa_to_fp8(
        uint4 rx, unsigned re, unsigned (&k_out)[4], float& out_scale) {
        const unsigned max_e = __reduce_max_sync(0xffffffffu, re);
        out_scale = (max_e == 0u) ? 0.0f : __uint_as_float(max_e << 23);
        if (re == max_e) {
            k_out[0] = rx.x;
            k_out[1] = rx.y;
            k_out[2] = rx.z;
            k_out[3] = rx.w;
        } else {
            const unsigned diff = max_e - re;
            const unsigned sh_h2 = (diff <= 24u) ? ue8m0_f16x2(127u - diff) : 0u;
            auto scale4 = [&](unsigned w) __attribute__((always_inline)) -> unsigned {
                const unsigned h0 = hmul2(cvt_e4m3x2_f16x2(w & 0xffffu), sh_h2);
                const unsigned h1 = hmul2(cvt_e4m3x2_f16x2(w >> 16), sh_h2);
                return f16x2_pair_to_e4m3x4(h0, h1);
            };
            k_out[0] = scale4(rx.x);
            k_out[1] = scale4(rx.y);
            k_out[2] = scale4(rx.z);
            k_out[3] = scale4(rx.w);
        }
    }

    // Directly decodes NVFP4 B1 nibbles + E4M3 group scales into per-key FP8 E4M3
    // by folding (448/6) / max_s into the decode_b1 scale argument (zero extra HMUL2).
    __device__ __forceinline__ static void decode_long_to_fp8(
        unsigned w0, unsigned w1, unsigned re, unsigned (&k_out)[4], float& out_scale) {
        namespace cd = nvfp4_kv::codec;
        const unsigned e7 = re & 0x7fu;
        const unsigned max_e = __reduce_max_sync(0xffffffffu, e7);
        const unsigned max_h2 = e4m3_scale_half2(max_e);
        const unsigned cur_h2 = e4m3_scale_half2(e7);
        float max_s, cur_s;
        asm("cvt.f32.f16 %0, %1;" : "=f"(max_s) : "h"(static_cast<std::uint16_t>(max_h2 & 0xffffu)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(cur_s) : "h"(static_cast<std::uint16_t>(cur_h2 & 0xffffu)));
        out_scale = max_s * (6.0f / 448.0f);
        // cur_s / max_s <= 1.0 -> s_scaled <= (448/6)*64 = 4778.7 (always fits in FP16).
        const float s_scaled = (max_e != 0u) ? ((cur_s * __frcp_rn(max_s)) * (448.0f * 64.0f / 6.0f)) : 0.0f;
        const unsigned s_h2 = pack_half2(s_scaled, s_scaled);
        unsigned lo[4], hi[4];
        cd::decode_b1<cd::Mix::fma>(w0, s_h2, s_h2, lo);
        cd::decode_b1<cd::Mix::fma>(w1, s_h2, s_h2, hi);
        k_out[0] = f16x2_pair_to_e4m3x4(lo[0], lo[1]);
        k_out[1] = f16x2_pair_to_e4m3x4(lo[2], lo[3]);
        k_out[2] = f16x2_pair_to_e4m3x4(hi[0], hi[1]);
        k_out[3] = f16x2_pair_to_e4m3x4(hi[2], hi[3]);
    }

    // Cooperative 4-warp (WG1) transpose of K_fp8 [4 planes][64 keys][128 B]
    // into V_fp8_T [512 dims][64 keys] (64B swizzle) via ldmatrix.x4.trans + 4x PRMT + stmatrix.x4.
    // Runs inside WG1 in parallel with WG0's QK^T + Softmax so Producer stays 100% transpose-free.
    __device__ __forceinline__ static void transpose_k_to_v_wg1(
        std::uint32_t k_stage_base, std::uint32_t v_stage_base, int warp, int lane) {
        const int plane = warp;                 // 0..3 -> 128 dims per warp
        const int d_warp = warp * 128;          // 0, 128, 256, 384
        const int mat = lane >> 3;              // 0..3
        const int r = lane & 7;                 // 0..7
        const int k_sub = ((mat >> 1) << 4) + ((r >> 1) << 2) + ((mat & 1) << 1) + (r & 1);
        const std::uint32_t k_plane_base = k_stage_base + static_cast<std::uint32_t>(plane * (kBlock * 128));
        #pragma unroll 1
        for (int d16 = 0; d16 < 8; ++d16) {
            const int d0 = d_warp + d16 * 16;
            const int c16 = d16;
            const int v_dim = d0 + (r << 1) + (mat & 1);
            const int v_swz = (v_dim >> 1) & 3;
            const int k_row0 = k_sub;
            const int k_row1 = 32 + k_sub;
            const std::uint32_t k_addr0 =
                k_plane_base + static_cast<std::uint32_t>(k_row0 * 128 + ((c16 ^ (k_row0 & 7)) << 4));
            const std::uint32_t k_addr1 =
                k_plane_base + static_cast<std::uint32_t>(k_row1 * 128 + ((c16 ^ (k_row1 & 7)) << 4));
            unsigned a0, a1, a2, a3, b0, b1, b2, b3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(k_addr0) : "memory");
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(k_addr1) : "memory");
            const unsigned o0 = __byte_perm(a0, a1, 0x6420u);
            const unsigned o1 = __byte_perm(a0, a1, 0x7531u);
            const unsigned o2 = __byte_perm(a2, a3, 0x6420u);
            const unsigned o3 = __byte_perm(a2, a3, 0x7531u);
            const std::uint32_t v_addr0 =
                v_stage_base + static_cast<std::uint32_t>(v_dim * 64 + (((mat >> 1) ^ v_swz) << 4));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                         :: "r"(v_addr0), "r"(o0), "r"(o1), "r"(o2), "r"(o3) : "memory");
            const unsigned p0 = __byte_perm(b0, b1, 0x6420u);
            const unsigned p1 = __byte_perm(b0, b1, 0x7531u);
            const unsigned p2 = __byte_perm(b2, b3, 0x6420u);
            const unsigned p3 = __byte_perm(b2, b3, 0x7531u);
            const std::uint32_t v_addr1 =
                v_stage_base + static_cast<std::uint32_t>(v_dim * 64 + (((2 + (mat >> 1)) ^ v_swz) << 4));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                         :: "r"(v_addr1), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
        }
    }

    struct KeyRef {
        const std::uint8_t* data;
        const std::uint8_t* scales;
        unsigned meta;
    };

    __device__ __forceinline__ static void producer(const Arguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const int pt = threadIdx.x - 2 * kWarpgroup;
        const int warp = pt >> 5;
        const int lane = pt & 31;
        const std::uint32_t smem_base = shared_address(smem);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        auto* scan = reinterpret_cast<std::uint32_t*>(smem + kScanOffset);
        auto* meta = reinterpret_cast<std::uint32_t*>(smem + kMetaOffset);
        auto* su_smem = reinterpret_cast<SwaUnion<R>*>(smem + kSwaUnionOffset);
        auto* k_scale = reinterpret_cast<float*>(smem + kKScaleOffset);

        if (pt == 0) *su_smem = swa_union<R>(in, grp);
        named_barrier(kBarProducer, kProducerThreads);
        const std::uint32_t ns = su_smem->count();
        const bool has_long = request_has_long_kv(in, grp.request);
        const bool overlap_union = has_long && (ns > kBlock);
        std::uint32_t nu = 0;
        std::uint32_t* unions = has_long ? BaseS16::union_slot(args) : nullptr;
        std::uint32_t total = ns;
        std::uint32_t blocks = 1;
        if (!overlap_union) {
            if (has_long) {
                nu = BaseS16::build_union(args, in, grp, unions, scan, smem + kKOffset + kKBytes);
            }
            total = ns + nu;
            blocks = total == 0 ? 1u : (total + kBlock - 1) / kBlock;
            if (pt == 0) {
                meta[0] = total;
                meta[1] = nu;
            }
        }

        const std::uint32_t* page_ids = has_long ? in.pages.requests[grp.request].page_ids : nullptr;
        const std::uint32_t page_count = has_long ? in.pages.requests[grp.request].page_count : 0u;
        const std::uint32_t rows_per_page =
            has_long ? (in.pages.tokens_per_page / (in.long_kv == SparseMlaLongKv::c2 ? 2u : 1u)) : 1u;
        const int rpp_shift = __ffs(rows_per_page) - 1;

        auto fetch_entry = [&](std::uint32_t b) {
            const std::uint32_t s = kBlock * b + 8 * warp + lane;
            return lane < 8 && s >= ns && s < total ? __ldcg(unions + (s - ns)) : 0u;
        };
        auto fetch_page = [&](std::uint32_t b, std::uint32_t entry) {
            const std::uint32_t s = kBlock * b + 8 * warp + lane;
            if (lane < 8 && s >= ns && s < total) {
                const std::uint32_t pos = entry & 0xffffffu;
                const std::uint32_t p_idx = pos >> rpp_shift;
                if (p_idx < page_count) return page_ids[p_idx];
                return 0xffffffffu;
            }
            return 0u;
        };
        auto resolve = [&](std::uint32_t b, std::uint32_t entry, std::uint32_t page) {
            KeyRef r{nullptr, nullptr, 0};
            const std::uint32_t s = kBlock * b + 8 * warp + lane;
            if (lane >= 8 || s >= total) return r;
            if (s < ns) {
                const std::uint32_t su_hist = su_smem->history();
                unsigned mask = 0;
                if (s < su_hist) {
                    const std::uint32_t q = su_smem->hb + s;
                    const auto history = in.swa_history[grp.request].ring;
                    const auto row = history.row(history.layout.slot_for_position(q));
                    r.data = row.data;
                    r.scales = row.scales;
                    #pragma unroll
                    for (int i = 0; i < R; ++i) mask |= static_cast<unsigned>(q >= su_smem->row_hb[i]) << i;
                } else {
                    const std::uint32_t q = su_smem->cb + (s - su_hist);
                    const auto current = in.swa_current[grp.request].ring;
                    const auto row = current.row(current.layout.slot_for_position(q));
                    r.data = row.data;
                    r.scales = row.scales;
                    #pragma unroll
                    for (int i = 0; i < R; ++i)
                        mask |= static_cast<unsigned>(q >= su_smem->row_cb[i] && q < su_smem->row_ce[i]) << i;
                }
                r.meta = 1u | (mask << 8);
            } else {
                if (page < in.latent.num_pages) {
                    const std::uint32_t pos = entry & 0xffffffu;
                    const auto row = in.latent.page(page).row(pos & (rows_per_page - 1u));
                    r.data = row.data;
                    r.scales = row.scales;
                    r.meta = 3u | ((entry >> 24) << 8);
                }
            }
            return r;
        };

        struct Raw {
            uint4 x;
            unsigned e;
        };
        auto load_kind = [&](auto long_tag, const std::uint8_t* data, const std::uint8_t* scales) {
            constexpr bool kLong = decltype(long_tag)::value;
            Raw r{make_uint4(0, 0, 0, 0), 0u};
            if constexpr (!kLong) {
                r.x = *(reinterpret_cast<const uint4*>(data) + lane);
                r.e = scales[lane >> 1];
            } else {
                const uint2 v = *(reinterpret_cast<const uint2*>(data) + lane);
                r.x.x = v.x;
                r.x.y = v.y;
                r.e = scales[lane];
            }
            return r;
        };
        auto load = [&](const KeyRef& t, int u) {
            const unsigned m = __shfl_sync(0xffffffffu, t.meta, u);
            const auto data = reinterpret_cast<const std::uint8_t*>(
                __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(t.data), u));
            const auto scales = reinterpret_cast<const std::uint8_t*>(
                __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(t.scales), u));
            Raw r{make_uint4(0, 0, 0, 0), 0u};
            if (m & 1u) r = (m & 2u) ? load_kind(std::true_type{}, data, scales) : load_kind(std::false_type{}, data, scales);
            return r;
        };
        auto load_quarter = [&](const KeyRef& t, Raw (&ring)[4], int slot, int q) {
            const unsigned v8 = __ballot_sync(0xffffffffu, lane < 8 && (t.meta & 1u)) & 0xffu;
            const unsigned l8 = __ballot_sync(0xffffffffu, lane < 8 && (t.meta & 2u)) & 0xffu;
            const unsigned v2 = (v8 >> (2 * q)) & 0x3u, l2 = (l8 >> (2 * q)) & 0x3u;
            if (v2 == 0x3u && (l2 == 0 || l2 == 0x3u)) {
                const std::uint8_t* data[2];
                const std::uint8_t* scales[2];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    data[u] = reinterpret_cast<const std::uint8_t*>(
                        __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(t.data), 2 * q + u));
                    scales[u] = reinterpret_cast<const std::uint8_t*>(
                        __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(t.scales), 2 * q + u));
                }
                if (l2) {
                    ring[2 * slot + 0] = load_kind(std::true_type{}, data[0], scales[0]);
                    ring[2 * slot + 1] = load_kind(std::true_type{}, data[1], scales[1]);
                } else {
                    ring[2 * slot + 0] = load_kind(std::false_type{}, data[0], scales[0]);
                    ring[2 * slot + 1] = load_kind(std::false_type{}, data[1], scales[1]);
                }
            } else {
                ring[2 * slot + 0] = load(t, 2 * q + 0);
                ring[2 * slot + 1] = load(t, 2 * q + 1);
            }
        };

        auto st4 = [](std::uint32_t addr, const unsigned (&v)[4]) {
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(addr),
                         "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
        };

        auto store_k_fp8 = [&](auto long_tag, std::uint32_t k_warp_base, float* k_scale_stage, int u, const Raw& r) {
            constexpr bool kLong = decltype(long_tag)::value;
            unsigned k_out[4];
            float ks = 0.0f;
            if constexpr (!kLong) {
                quant_swa_to_fp8(r.x, r.e, k_out, ks);
            } else {
                decode_long_to_fp8(r.x.x, r.x.y, r.e, k_out, ks);
            }
            const std::uint32_t k_addr = k_warp_base + static_cast<std::uint32_t>(u * 128) + (((lane & 7) ^ (u & 7)) << 4);
            st4(k_addr, k_out);
            if (lane == 0) k_scale_stage[8 * warp + u] = ks;
        };

        std::uint32_t b_start = 0;
        if (overlap_union) {
            const KeyRef swa0 = resolve(0, 0u, 0u);
            Raw r0[4];
            load_quarter(swa0, r0, 0, 0);
            load_quarter(swa0, r0, 1, 1);
            const std::uint32_t k_stage0 = smem_base + kKOffset;
            const std::uint32_t k_warp0 = k_stage0 + (lane >> 3) * (kBlock * 128) + 8 * warp * 128;
            const unsigned key_meta0 = __shfl_sync(0xffffffffu, swa0.meta, lane & 7);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int slot = q & 1;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    store_k_fp8(std::false_type{}, k_warp0, k_scale, 2 * q + i, r0[2 * slot + i]);
                }
                if (q < 2) load_quarter(swa0, r0, slot, q + 2);
            }
            if (lane < 8) smem[kMaskOffset + 8 * warp + lane] = static_cast<std::uint8_t>(key_meta0 >> 8);
            if (pt == 0) meta[0] = 0xffffffffu;
            fence_proxy_async_shared();
            mbarrier_arrive(full + 0);

            nu = BaseS16::build_union(args, in, grp, unions, scan, smem + kKOffset + kKBytes);
            total = ns + nu;
            blocks = (total + kBlock - 1) / kBlock;
            if (pt == 0) {
                meta[0] = total;
                meta[1] = nu;
            }
            b_start = 1;
        }

        std::uint32_t e0 = nu ? fetch_entry(b_start) : 0u;
        std::uint32_t e1 = nu ? fetch_entry(b_start + 1) : 0u;
        std::uint32_t entry_b2 = nu ? fetch_entry(b_start + 2) : 0u;
        std::uint32_t p0 = nu ? fetch_page(b_start, e0) : 0u;
        std::uint32_t p1 = nu ? fetch_page(b_start + 1, e1) : 0u;
        KeyRef cur = resolve(b_start, e0, p0);
        KeyRef next = resolve(b_start + 1, e1, p1);
        Raw ring[4];
        load_quarter(cur, ring, 0, 0);
        load_quarter(cur, ring, 1, 1);

        for (std::uint32_t b = b_start; b < blocks; ++b) {
            const int stage = b & 1;
            const std::uint32_t page_b2 = nu ? fetch_page(b + 2, entry_b2) : 0u;
            if (b >= 2) wait_phase(empty + stage, ((b >> 1) - 1) & 1);
            const std::uint32_t k_stage_base = smem_base + kKOffset + stage * kKBytes;
            const std::uint32_t k_warp_base = k_stage_base + (lane >> 3) * (kBlock * 128) + 8 * warp * 128;
            float* k_scale_stage = k_scale + stage * 64;
            const unsigned key_meta = __shfl_sync(0xffffffffu, cur.meta, lane & 7);
            const unsigned v8 = __ballot_sync(0xffffffffu, lane < 8 && (key_meta & 1u)) & 0xffu;
            const unsigned l8 = __ballot_sync(0xffffffffu, lane < 8 && (key_meta & 2u)) & 0xffu;

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int slot = q & 1;
                const unsigned v2 = (v8 >> (2 * q)) & 0x3u, l2 = (l8 >> (2 * q)) & 0x3u;
                if (v2 == 0x3u && l2 == 0x3u) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) store_k_fp8(std::true_type{}, k_warp_base, k_scale_stage, 2 * q + i, ring[2 * slot + i]);
                } else if (v2 == 0x3u && l2 == 0) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) store_k_fp8(std::false_type{}, k_warp_base, k_scale_stage, 2 * q + i, ring[2 * slot + i]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int u = 2 * q + i;
                        if ((v8 >> u) & 1u) {
                            if ((l8 >> u) & 1u) store_k_fp8(std::true_type{}, k_warp_base, k_scale_stage, u, ring[2 * slot + i]);
                            else store_k_fp8(std::false_type{}, k_warp_base, k_scale_stage, u, ring[2 * slot + i]);
                        } else {
                            const unsigned z[4] = {0u, 0u, 0u, 0u};
                            const std::uint32_t k_addr =
                                k_warp_base + static_cast<std::uint32_t>(u * 128) + (((lane & 7) ^ (u & 7)) << 4);
                            st4(k_addr, z);
                            if (lane == 0) k_scale_stage[8 * warp + u] = 0.0f;
                        }
                    }
                }
                if (q < 2) load_quarter(cur, ring, slot, q + 2);
                else load_quarter(next, ring, slot, q - 2);
            }
            if (lane < 8) smem[kMaskOffset + stage * kBlock + 8 * warp + lane] = static_cast<std::uint8_t>(key_meta >> 8);
            fence_proxy_async_shared();
            mbarrier_arrive(full + stage);
            cur = next;
            next = resolve(b + 2, entry_b2, page_b2);
            entry_b2 = nu ? fetch_entry(b + 3) : 0u;
        }
    }

    __device__ __forceinline__ static float row_sink2(const SparseMlaInputs& in, int m) { return in.sink[m % H] * kLog2e; }

    __device__ __forceinline__ static void run(const Arguments& args, std::uint32_t cap) {
        extern __shared__ unsigned char raw_shared[];
        std::uint8_t* smem = raw_shared + ((1024u - (shared_address(raw_shared) & 1023u)) & 1023u);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        const auto& in = args.in;

        wait_prerequisite_grid();
        Group grp;
        if (!find_group<R, true>(in, blockIdx.x, grp, cap)) {
            allow_dependent_grid();
            return;
        }
        if (in.swa_current[grp.request].ring.block.data == nullptr &&
            in.swa_history[grp.request].ring.block.data == nullptr &&
            !request_has_long_kv(in, grp.request)) {
            allow_dependent_grid();
            zero_ctx_rows<H, kThreads>(args.out, grp.row0, grp.rows, 0, H, threadIdx.x);
            return;
        }

        if (threadIdx.x == 0) {
            for (int s = 0; s < 2; ++s) {
                mbarrier_init(full + s, kProducerThreads);
                mbarrier_init(empty + s, 2 * kWarpgroup);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x >= 2 * kWarpgroup) {
            set_max_registers_dec<kProducerRegisters>();
            producer(args, grp, smem);
            return;
        }

        if (threadIdx.x < kWarpgroup) {
            set_max_registers_inc<kWg0Registers>();
            consumer<0>(args, grp, smem);
            set_max_registers_dec<kProducerRegisters>();
        } else {
            set_max_registers_inc<kWg1Registers>();
            consumer<1>(args, grp, smem);
            set_max_registers_dec<kProducerRegisters>();
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void consumer(const Arguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const int ct = threadIdx.x;
        const int wt = ct % kWarpgroup;
        const int warp = wt / 32;
        const int lane = wt % 32;
        const int g = lane / 4;
        const int t = lane % 4;

        allow_dependent_grid();
        load_q_fp8(in, grp, smem + kQOffset, reinterpret_cast<float*>(smem + kQScaleOffset), ct);
        fence_proxy_async_shared();
        named_barrier(kBarConsumers, 2 * kWarpgroup);

        Acc256 o;
        #pragma unroll
        for (int i = 0; i < 128; ++i) o.v[i] = 0.0f;

        std::uint32_t blocks = 1;
        if constexpr (Wg == 0) {
            {
                const int m0 = 16 * warp + g;
                if (t == 0) {
                    reinterpret_cast<float*>(smem + kOScaleOffset)[m0] = 0.0f;
                    reinterpret_cast<float*>(smem + kOScaleOffset)[m0 + 8] = 0.0f;
                }
            }
            float m_run[2] = {-INFINITY, -INFINITY};
            float l_run[2] = {0.0f, 0.0f};
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int stage = b & 1;
                wait_phase(reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset) + stage, (b >> 1) & 1);
                if (b <= 1) {
                    const std::uint32_t total = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];
                    blocks = (total == 0xffffffffu) ? 2u : (total == 0 ? 1u : (total + kBlock - 1) / kBlock);
                }
                wgmma::Accumulator<64> s;
                {
                    const auto q_desc = kmajor128(smem + kQOffset);
                    const auto k_desc = kmajor128(smem + kKOffset + stage * kKBytes);
                    wgmma::fence();
                    #pragma unroll
                    for (int kc = 0; kc < 4; ++kc) {
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const auto a = advance(q_desc, kc * 64 * 128 + ks * 32);
                            const auto bdesc = advance(k_desc, kc * kBlock * 128 + ks * 32);
                            if (kc == 0 && ks == 0) wgmma::Mma<64>::e4m3<wgmma::Accumulate::overwrite>(a, bdesc, s);
                            else wgmma::Mma<64>::e4m3<wgmma::Accumulate::add>(a, bdesc, s);
                        }
                    }
                    wgmma::commit_group();
                    wgmma::wait_group<0>();
                }

                const int m0 = 16 * warp + g;
                const auto* mask_bytes = smem + kMaskOffset + stage * kBlock;
                const float* ks_stage = reinterpret_cast<const float*>(smem + kKScaleOffset) + stage * 64;
                const float qs0 = reinterpret_cast<const float*>(smem + kQScaleOffset)[m0];
                const float qs1 = reinterpret_cast<const float*>(smem + kQScaleOffset)[m0 + 8];
                const int row_bit0 = m0 < R * H ? m0 / H : 16;
                const int row_bit1 = m0 + 8 < R * H ? (m0 + 8) / H : 16;
                float mx[2] = {-INFINITY, -INFINITY};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned mk_j = *reinterpret_cast<const std::uint16_t*>(mask_bytes + 8 * j + 2 * t);
                    const float2 ksc = *reinterpret_cast<const float2*>(ks_stage + 8 * j + 2 * t);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int hh = q / 2;
                        const bool vis = (mk_j >> (8 * (q & 1) + (hh ? row_bit1 : row_bit0))) & 1u;
                        const float sc = (hh ? qs1 : qs0) * ((q & 1) ? ksc.y : ksc.x);
                        const float sv = vis ? (s.values[4 * j + q] * sc) : -INFINITY;
                        s.values[4 * j + q] = sv;
                        mx[hh] = fmaxf(mx[hh], sv);
                    }
                }
                float* alpha_buf = reinterpret_cast<float*>(smem + kAlphaOffset) + stage * 64;
                float* o_scale_smem = reinterpret_cast<float*>(smem + kOScaleOffset);
                float m_use[2];
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
                    const float m_new = fmaxf(m_run[hh], mx[hh]);
                    m_use[hh] = m_new == -INFINITY ? 0.0f : m_new;
                    const float a_soft = fast_exp2(m_run[hh] - m_use[hh]);
                    m_run[hh] = m_new;
                    l_run[hh] *= a_soft;
                    if (t == 0) alpha_buf[m0 + 8 * hh] = o_scale_smem[m0 + 8 * hh] * a_soft;
                }
                // Compute P * k_scale in place and track per-row block amax for FP8 P quantization.
                float p_amax[2] = {0.0f, 0.0f};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 ksc = *reinterpret_cast<const float2*>(ks_stage + 8 * j + 2 * t);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int hh = q / 2;
                        const float pv = fast_exp2(s.values[4 * j + q] - m_use[hh]);
                        l_run[hh] += pv;
                        const float pvs = pv * ((q & 1) ? ksc.y : ksc.x);
                        s.values[4 * j + q] = pvs;
                        p_amax[hh] = fmaxf(p_amax[hh], pvs);
                    }
                }
                float inv_s[2];
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    p_amax[hh] = fmaxf(p_amax[hh], __shfl_xor_sync(0xffffffffu, p_amax[hh], 1));
                    p_amax[hh] = fmaxf(p_amax[hh], __shfl_xor_sync(0xffffffffu, p_amax[hh], 2));
                    const float o_prev = alpha_buf[m0 + 8 * hh];
                    const float s_new = fmaxf(o_prev, p_amax[hh] * (1.0f / 448.0f));
                    const float o_alpha = (s_new > 0.0f) ? (o_prev * __frcp_rn(s_new)) : 1.0f;
                    if (t == 0) {
                        alpha_buf[m0 + 8 * hh] = o_alpha;
                        o_scale_smem[m0 + 8 * hh] = s_new;
                    }
                    inv_s[hh] = (s_new > 0.0f) ? __frcp_rn(s_new) : 0.0f;
                }
                // Store FP8 P into 64B-swizzled p_smem[stage] via 8 x STS.32 (paired across t^1).
                {
                    std::uint8_t* p_smem = smem + kPOffset + stage * kPBytes;
                    const int p_row = m0 + 8 * (t & 1);
                    const int p_swz = (p_row >> 1) & 3;
                    const int p_rem_t = 2 * (t & 2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const unsigned c0 = static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
                            make_float2(s.values[4 * j + 0] * inv_s[0], s.values[4 * j + 1] * inv_s[0]),
                            __NV_SATFINITE, __NV_E4M3));
                        const unsigned c1 = static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
                            make_float2(s.values[4 * j + 2] * inv_s[1], s.values[4 * j + 3] * inv_s[1]),
                            __NV_SATFINITE, __NV_E4M3));
                        const unsigned mine = (t & 1) ? c1 : c0;
                        const unsigned other = (t & 1) ? c0 : c1;
                        const unsigned peer = __shfl_xor_sync(0xffffffffu, other, 1);
                        const unsigned w32 = (t & 1) ? (peer | (mine << 16)) : (mine | (peer << 16));
                        const int c16 = j >> 1;
                        const int rem = (j & 1) * 8 + p_rem_t;
                        *reinterpret_cast<unsigned*>(p_smem + p_row * 64 + ((c16 ^ p_swz) << 4) + rem) = w32;
                    }
                }
                fence_proxy_async_shared();
                // Full barrier exchanges P_fp8[stage] (from WG0) and V_fp8_T[stage] (transposed by WG1).
                named_barrier(stage == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);

                const float a0 = alpha_buf[m0];
                const float a1 = alpha_buf[m0 + 8];
                if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= a0;
                        o.v[4 * jj + 1] *= a0;
                        o.v[4 * jj + 2] *= a1;
                        o.v[4 * jj + 3] *= a1;
                    }
                }
                {
                    const auto p_desc = kmajor64(smem + kPOffset + stage * kPBytes);
                    const std::uint8_t* tile_v = smem + kVOffset + stage * kVBytes;
                    const auto v_desc0 = kmajor64(tile_v);
                    const auto v_desc1 = kmajor64(tile_v + 8192);
                    wgmma::fence();
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const auto pd = advance(p_desc, ks * 32);
                        wgmma_m64n128k32_ss_e4m3_add(pd, advance(v_desc0, ks * 32), o.v);
                        wgmma_m64n128k32_ss_e4m3_add(pd, advance(v_desc1, ks * 32), o.v + 64);
                    }
                    wgmma::commit_group();
                    wgmma::wait_group<0>();
                }
                mbarrier_arrive(reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset) + 2 + stage);
            }
            const int m0 = 16 * warp + g;
            const auto* o_scale_smem = reinterpret_cast<const float*>(smem + kOScaleOffset);
            float inv[2];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float l = l_run[hh];
                l += __shfl_xor_sync(0xffffffffu, l, 1);
                l += __shfl_xor_sync(0xffffffffu, l, 2);
                const int m = m0 + 8 * hh;
                inv[hh] = (m_run[hh] == -INFINITY) ? 0.0f : (o_scale_smem[m] * __frcp_rn(l + exp2f(row_sink2(in, m) - m_run[hh])));
            }
            auto* inv_buf = reinterpret_cast<float*>(smem + kInvOffset);
            if (t == 0) {
                inv_buf[m0] = inv[0];
                inv_buf[m0 + 8] = inv[1];
            }
            bar_arrive(kBarInv, 2 * kWarpgroup);
            BaseS16::template epilogue<0>(args, grp, smem, o, inv[0], inv[1], warp, g, t);
        } else {
            const int m0 = 16 * warp + g;
            const std::uint32_t smem_base = shared_address(smem);
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int stage = b & 1;
                wait_phase(reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset) + stage, (b >> 1) & 1);
                if (b <= 1) {
                    const std::uint32_t total = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];
                    blocks = (total == 0xffffffffu) ? 2u : (total == 0 ? 1u : (total + kBlock - 1) / kBlock);
                }
                // Transpose K_fp8[stage] -> V_fp8_T[stage] in parallel with WG0's QK^T + Softmax.
                transpose_k_to_v_wg1(
                    smem_base + kKOffset + stage * kKBytes,
                    smem_base + kVOffset + stage * kVBytes,
                    warp, lane);
                fence_proxy_async_shared();
                named_barrier(stage == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                const float* alpha_buf = reinterpret_cast<const float*>(smem + kAlphaOffset) + stage * 64;
                const float a0 = alpha_buf[m0];
                const float a1 = alpha_buf[m0 + 8];
                if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= a0;
                        o.v[4 * jj + 1] *= a0;
                        o.v[4 * jj + 2] *= a1;
                        o.v[4 * jj + 3] *= a1;
                    }
                }
                const auto p_desc = kmajor64(smem + kPOffset + stage * kPBytes);
                const std::uint8_t* tile_v = smem + kVOffset + stage * kVBytes;
                const auto v_desc0 = kmajor64(tile_v + 16384);
                const auto v_desc1 = kmajor64(tile_v + 24576);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const auto pd = advance(p_desc, ks * 32);
                    wgmma_m64n128k32_ss_e4m3_add(pd, advance(v_desc0, ks * 32), o.v);
                    wgmma_m64n128k32_ss_e4m3_add(pd, advance(v_desc1, ks * 32), o.v + 64);
                }
                wgmma::commit_group();
                wgmma::wait_group<0>();
                mbarrier_arrive(reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset) + 2 + stage);
            }
            named_barrier(kBarInv, 2 * kWarpgroup);
            const auto* inv_buf = reinterpret_cast<const float*>(smem + kInvOffset);
            BaseS16::template epilogue<1>(args, grp, smem, o, inv_buf[m0], inv_buf[m0 + 8], warp, g, t);
        }
    }
};

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla::rows

#include "sparse_mla_rows_r5.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla::rows {

template <class Kernel>
__global__ void __launch_bounds__(Kernel::kThreads, 1) rows_kernel(const __grid_constant__ Arguments args,
                                                                                  std::uint32_t cap) {
    wait_prerequisite_grid();
    if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u) {
        const std::uint32_t valid_rows = live_rows(args.in, cap);
        zero_fp8_blk128_tail_scales<Kernel::kCtxHeads>(args.out, valid_rows, threadIdx.x, Kernel::kThreads);
    }
    Kernel::run(args, cap);
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla::rows
