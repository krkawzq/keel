#pragma once

// Swap-AB, 16-bit staging family (C1-S16): keys are the WGMMA M dimension
// (64 per tile), N = heads. Each record is decoded once, by dedicated decoder
// warpgroups, into a 16-bit tile in shared memory (K-major, 128-byte swizzle,
// one 8 KB block per 64 dims). The MMA warpgroup reads that tile twice with
// shared-memory descriptors: K-major as A of S^T = K Q^T, and MN-major
// (transposed) as A of O^T = V^T P^T.
//
// Roles: warpgroup 0 issues the MMAs and the softmax; warpgroups 1..Decoders
// decode; the last warpgroup gathers records. Two decoded tiles alternate so
// decoding tile t + 1 overlaps the MMAs of tile t. After the loop the MMA
// warpgroup stages the unnormalized O in shared memory; the split merge (E3)
// and the epilogue (inverse RoPE + act_quant per 32 dims) work on that
// staging, one 32-dim group per thread.

#include "sparse_mla_producer.cuh"
#include "common/sm90_tma.cuh"

// Decoder lane mapping: eight consecutive lanes own eight consecutive keys and
// each lane decodes a 32-channel run with wide shared loads. Defining it to 0
// keeps the 8-channel-unit loop.
#ifndef DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE
#define DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE 1
#endif

namespace deepseek_v41::kernels::sm90a::sparse_mla {

template <int Heads, mma::Type T, int Decoders, int Stages, Load Gather, LongCodec Codec, bool Debug,
          SparseMlaReduce Reduce = SparseMlaReduce::last_cta, SplitConfig Split = SplitConfig{}>
struct SwapS16 {
    static_assert(Reduce != SparseMlaReduce::none);
    static constexpr bool kCluster = Reduce == SparseMlaReduce::cluster || Reduce == SparseMlaReduce::cluster_push;
    static constexpr SparseMlaReduce kReduce = Reduce;
    static constexpr int kHeadGroups = Split.head_groups;
    static constexpr int kCtxHeads = Heads * kHeadGroups;
    static constexpr int kResident = Split.resident;
    static_assert(kResident == 0 || (kHeadGroups == 1 && (kResident == 1 ? Reduce == SparseMlaReduce::last_cta
                                                                          : Reduce == SparseMlaReduce::cluster)));
    static_assert(kHeadGroups == 1 || (kHeadGroups == 2 && !Debug));
    static_assert(T == mma::Type::f16 ? (Codec == LongCodec::b1 || Codec == LongCodec::b2)
                                      : (Codec == LongCodec::b3 || Codec == LongCodec::b4));
    static constexpr int N = Heads;
    static constexpr int J = N / 8;
    static constexpr int kDecoderThreads = Decoders * kWarpgroup;
    static constexpr int kProducerBase = kWarpgroup + kDecoderThreads;
    static constexpr int kThreads = kProducerBase + kWarpgroup;
    // Threads that take part in the split tail (merge + epilogue).
    static constexpr int kTailThreads = kThreads >= 512 ? 512 : 256;
    static_assert(!kCluster || kTailThreads == kThreads);
    static constexpr int kTailBarrier = 2;
    using Tail = SplitTail<Heads, kHeadGroups, kTailThreads, kTailBarrier>;
    using Mma = mma::Wgmma<N, T>;
    using Acc = mma::Acc<N>;
    using LongDec = LongDecode<Codec>;
    static constexpr float kLongFactor = static_cast<float>(1u << -LongDec::kExponent);

    static constexpr int kTileBytes = kTileKeys * kDim * 2;  // 64 KB decoded tile
    static constexpr int kGroupStride = 36;                  // floats per staged 32-dim group (padded)

    // Shared-memory layout (offsets from a 1024-aligned base).
    static constexpr int kDecOffset = 0;
    static constexpr int kQOffset = kDecOffset + 2 * kTileBytes;
    static constexpr int kPOffset = kQOffset + 8 * N * 128;
    static constexpr int kStageOffset = (kPOffset + 2 * N * 128 + 1023) / 1024 * 1024;
    static constexpr int kMaxOffset = kStageOffset + Stages * kStageBytes;
    static constexpr int kSumOffset = kMaxOffset + 4 * N * 4;
    static constexpr int kRopeOffset = kSumOffset + 4 * N * 4;
    static constexpr int kSinkOffset = kRopeOffset + 64 * 4;
    static constexpr int kMlOffset = kSinkOffset + N * 4;  // m[N], l[N], merge factors [splits][N]
    static constexpr int kBarrierOffset = (kMlOffset + (2 + 10) * N * 4 + 7) / 8 * 8;
    static constexpr int kFlagOffset = kBarrierOffset + (2 * Stages + 4) * 8;
    static constexpr int kTableOffset = (kFlagOffset + 16 + 15) / 16 * 16;
    static constexpr int kSharedBytes = kTableOffset + kSparseMlaTopK * 8 + 1024;
    static_assert(kSharedBytes <= 227 * 1024, "shared memory");
    static_assert(N * 16 * kGroupStride * 4 <= kTileBytes, "O staging reuses decoded tile 0");

    static constexpr int kMmaBarrier = 1;     // the MMA warpgroup
    static constexpr int kProducerBarrier = 15;

    static std::size_t workspace_bytes(std::uint32_t rows, std::uint32_t splits) {
        return Tail::workspace_bytes(rows, splits);
    }

    // First rank head of this CTA (E0 divides the rank's heads over blockIdx.z).
    __device__ static int head_offset() { return kHeadGroups > 1 ? static_cast<int>(blockIdx.z) * Heads : 0; }

    __device__ static mma::SharedDescriptor descriptor(const void* p) {
        return wgmma::make_shared_descriptor(p, 16, 1024, wgmma::Swizzle::bytes_128);
    }

    // ---- decode ---------------------------------------------------------------

    // One 8-dim unit (dims 8 d8 .. 8 d8 + 7) of one key into its swizzled
    // 16-byte slot of the decoded tile.
    __device__ static void decode_unit(const std::uint8_t* stage, bool long_range, int key, int d8, std::uint8_t* tile) {
        const std::uint8_t* scales = stage + kStageDataBytes;
        unsigned v[4];
        if (!long_range) {
            const uint2 raw = lds64(stage + key * kSwaStride + 8 * d8);
            const unsigned e = lds8(scales + key * kScaleStride + d8 / 4);
            unsigned a[2], b[2];
            if constexpr (T == mma::Type::f16) {
                const unsigned s = ue8m0_f16x2(e);
                mxfp8_swa::decode_f16(raw.x, s, a);
                mxfp8_swa::decode_f16(raw.y, s, b);
            } else {
                const unsigned s = mxfp8_swa::scale_bf16x2(e);
                mxfp8_swa::decode_bf16(raw.x, s, a);
                mxfp8_swa::decode_bf16(raw.y, s, b);
            }
            v[0] = a[0];
            v[1] = a[1];
            v[2] = b[0];
            v[3] = b[1];
        } else {
            const unsigned w = lds32(stage + key * kLongStride + 4 * d8);
            const unsigned e = lds8(scales + key * kScaleStride + d8 / 2);
            LongDec::word(w, LongDec::scale(e), v);
        }
        std::uint8_t* dst = tile + (d8 / 8) * 8192 + key * 128 + (((d8 % 8) ^ (key % 8)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(shared_address(dst)), "r"(v[0]), "r"(v[1]),
                     "r"(v[2]), "r"(v[3]) : "memory");
    }

#if defined(DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE) && DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE
    struct SwaDecode32 {
        uint4 lo;
        uint4 hi;
        unsigned scale;
    };

    struct LongDecode32 {
        uint4 words;
        unsigned scales;
    };

    template <bool LongRange>
    __device__ __forceinline__ static auto load_decode32(const std::uint8_t* data, const std::uint8_t* scales) {
        if constexpr (LongRange) {
            unsigned packed_scales;
            asm volatile("ld.shared.u16 %0, [%1];" : "=r"(packed_scales) : "r"(shared_address(scales)));
            return LongDecode32{lds128(data), packed_scales};
        } else {
            return SwaDecode32{lds128(data), lds128(data + 16), lds8(scales)};
        }
    }

    __device__ __forceinline__ static void store_decode8(unsigned dst, const unsigned (&v)[4]) {
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst), "r"(v[0]), "r"(v[1]), "r"(v[2]),
                     "r"(v[3]) : "memory");
    }

    __device__ __forceinline__ static void decode_unit(const SwaDecode32& raw, unsigned dst) {
        const unsigned scale =
            T == mma::Type::f16 ? ue8m0_f16x2(raw.scale) : mxfp8_swa::scale_bf16x2(raw.scale);
        const unsigned words[8] = {raw.lo.x, raw.lo.y, raw.lo.z, raw.lo.w, raw.hi.x, raw.hi.y, raw.hi.z, raw.hi.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned lo[2], hi[2];
            if constexpr (T == mma::Type::f16) {
                mxfp8_swa::decode_f16(words[2 * i], scale, lo);
                mxfp8_swa::decode_f16(words[2 * i + 1], scale, hi);
            } else {
                mxfp8_swa::decode_bf16(words[2 * i], scale, lo);
                mxfp8_swa::decode_bf16(words[2 * i + 1], scale, hi);
            }
            const unsigned values[4] = {lo[0], lo[1], hi[0], hi[1]};
            store_decode8(dst ^ (16 * i), values);
        }
    }

    __device__ __forceinline__ static void decode_unit(const LongDecode32& raw, unsigned dst) {
        unsigned lo, hi;
        if constexpr (Codec == LongCodec::b1) {
            const unsigned pair = nvfp4_kv::codec::scale_pair_f16(raw.scales);
            lo = nvfp4_kv::codec::low_half2(pair);
            hi = nvfp4_kv::codec::high_half2(pair);
        } else {
            lo = LongDec::scale(raw.scales & 0xffu);
            hi = LongDec::scale(raw.scales >> 8);
        }
        const unsigned words[4] = {raw.words.x, raw.words.y, raw.words.z, raw.words.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned values[4];
            LongDec::word(words[i], i < 2 ? lo : hi, values);
            store_decode8(dst ^ (16 * i), values);
        }
    }

    template <bool LongRange>
    __device__ __forceinline__ static void decode_tile(const std::uint8_t* stage, std::uint8_t* tile, int key, int strip,
                                                      int half) {
        constexpr int kStripDim = 64;
        constexpr int kStripBytes = kTileKeys * kStripDim * 2;
        constexpr int kDataBytes = kStripDim / (LongRange ? 2 : 1);
        constexpr int kScaleBytes = LongRange ? 4 : 2;
        constexpr int kRowStride = LongRange ? kLongStride : kSwaStride;
        constexpr int kAhead = LongRange && Codec == LongCodec::b1 && Decoders == 1 ? 4 : 2;
        static_assert(kDim % (kStripDim * Decoders * kAhead) == 0);

        const auto* data = stage + key * kRowStride + strip * kDataBytes + half * (kDataBytes / 2);
        const auto* scales =
            stage + kStageDataBytes + key * kScaleStride + strip * kScaleBytes + half * (kScaleBytes / 2);
        // The tile, strip and row bases are 128-byte aligned. XOR changes
        // just the 16-byte slot within the row and matches the K-major reader.
        const unsigned dst =
            shared_address(tile + strip * kStripBytes + key * 128 + (((4 * half) ^ (key & 7)) * 16));
        using Raw = decltype(load_decode32<LongRange>(data, scales));
        #pragma unroll 1
        for (int round = 0; round < kDim / (kStripDim * Decoders); round += kAhead) {
            Raw batch[kAhead];
            #pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const int step = (round + i) * Decoders;
                batch[i] = load_decode32<LongRange>(data + step * kDataBytes, scales + step * kScaleBytes);
            }
            #pragma unroll
            for (int i = 0; i < kAhead; ++i)
                decode_unit(batch[i], dst + (round + i) * Decoders * kStripBytes);
        }
    }

#endif

    __device__ static void decoder(const SparseMlaInputs& in, RowPlan plan, std::uint32_t row, std::uint32_t split,
                                   std::uint32_t splits, std::uint8_t* smem, std::uint64_t* raw_full,
                                   std::uint64_t* raw_empty, std::uint64_t* dec_full, std::uint64_t* dec_empty) {
        const int dt = threadIdx.x - kWarpgroup;
#if !(defined(DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE) && DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE)
        const int lane = dt % 32;
#endif
#if defined(DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE) && DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE
        // Eight consecutive lanes own eight consecutive keys. A lane keeps
        // that key and its 32-channel half as it advances by whole strips.
        const int key = (dt & 7) + 8 * ((dt / 16) & 7);
        const int strip = dt / kWarpgroup;
        const int half = (dt / 8) & 1;
#endif
        wait_prerequisite_grid();
        plan_long_split<Split.swa_last>(in, row, split, splits, plan);
        const std::uint32_t tiles = plan.tiles();
        for (std::uint32_t lt = 0; lt < tiles; ++lt) {
            const int stage_index = lt % Stages;
            const std::uint8_t* stage = smem + kStageOffset + stage_index * kStageBytes;
            std::uint8_t* tile = smem + kDecOffset + (lt % 2) * kTileBytes;
            const bool long_range = plan.tile(lt).long_range;
            mbarrier_wait(raw_full + stage_index, (lt / Stages) & 1);
            TRACE_POINT(dt == 0, 12, lt);
            if (lt >= 2) mbarrier_wait(dec_empty + lt % 2, ((lt / 2) - 1) & 1);
            TRACE_POINT(dt == 0, 13, lt);
#if defined(DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE) && DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE
            if (long_range)
                decode_tile<true>(stage, tile, key, strip, half);
            else
                decode_tile<false>(stage, tile, key, strip, half);
#else
            constexpr int kUnits = kTileKeys * kDim / 8;
            #pragma unroll 4
            for (int u = dt; u < kUnits; u += kDecoderThreads) decode_unit(stage, long_range, u >> 6, u & 63, tile);
#endif
            // Each thread orders its own tile writes before the MMA warpgroup's
            // wgmma reads them, then releases both barriers itself.
            fence_proxy_async_shared();
            mbarrier_arrive(raw_empty + stage_index);
            mbarrier_arrive(dec_full + lt % 2);
            TRACE_POINT(dt == 0, 14, lt);
        }
    }

    // ---- MMA warpgroup ------------------------------------------------------------

    __device__ static void load_q(const SparseMlaInputs& in, std::uint32_t row, std::uint8_t* q_smem, int tid) {
        const auto* q = in.q.row(row) + head_offset() * kDim;
        constexpr int kChunks = N * kDim / 8;
        constexpr int kPerThread = kChunks / kWarpgroup;
        uint4 raw[kPerThread];
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) raw[i] = reinterpret_cast<const uint4*>(q)[tid + i * kWarpgroup];
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int idx = tid + i * kWarpgroup;
            const int n = idx / (kDim / 8);
            const int d0 = (idx % (kDim / 8)) * 8;
            unsigned w[4] = {raw[i].x, raw[i].y, raw[i].z, raw[i].w};
            if constexpr (T == mma::Type::f16) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    w[p] = pack_half2(__uint_as_float(w[p] << 16), __uint_as_float(w[p] & 0xffff0000u));
                }
            }
            std::uint8_t* dst = q_smem + (d0 / 64) * N * 128 + swizzle_chunk(n, (d0 % 64) / 8);
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(shared_address(dst)), "r"(w[0]), "r"(w[1]),
                         "r"(w[2]), "r"(w[3]) : "memory");
        }
    }

    __device__ static void run(const KernelArguments& args, std::uint32_t rows) {
        extern __shared__ unsigned char raw_shared[];
        auto* smem = reinterpret_cast<std::uint8_t*>(
            (reinterpret_cast<std::uintptr_t>(raw_shared) + 1023) & ~static_cast<std::uintptr_t>(1023));
        if constexpr (Split.resident == 1) {
            run_items(args, SlotSchedule{args, rows});
        } else if constexpr (Split.resident == 2) {
            run_items(args, RowQueueSchedule<kCluster>{rows, reinterpret_cast<std::uint32_t*>(args.workspace),
                                                       reinterpret_cast<std::uint32_t*>(smem + kFlagOffset) + 1});
        } else {
            run_items(args, SingleItem{rows, args.row_base});
        }
    }

    // The (row, split) items of the schedule (sparse_mla_reduce.cuh). Each
    // role runs its own loop over the same item sequence, so a resident grid
    // keeps the per-role register allocation of a one-item CTA; items are
    // separated by CTA barriers and a fresh set of mbarriers.
    template <class Schedule>
    __device__ __forceinline__ static void run_items(const KernelArguments& args, Schedule sched) {
        extern __shared__ unsigned char raw_shared[];
        auto* smem = reinterpret_cast<std::uint8_t*>(
            (reinterpret_cast<std::uintptr_t>(raw_shared) + 1023) & ~static_cast<std::uintptr_t>(1023));
        auto* raw_full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* raw_empty = raw_full + Stages;
        auto* dec_full = raw_empty + Stages;
        auto* dec_empty = dec_full + 2;
        auto* flag = reinterpret_cast<std::uint32_t*>(smem + kFlagOffset);

        const auto& in = args.in;
        TRACE_INIT();
        TRACE_POINT(threadIdx.x == 0, 0, 0);
        if (threadIdx.x == 0) CTA_STAMP(0);
        std::uint32_t row, split;
        if (!sched.first(row, split)) {
            wait_prerequisite_grid();
            return;
        }
        if constexpr (Split.resident == 2) {
            // Tickets share workspace with the preceding invocation.
            wait_prerequisite_grid();
        }
        bool first_item = true;
        // begin_item runs in every role's own branch: CTA barriers in the
        // non-aligned form.
        auto begin_item = [&]() {
            if (!first_item) cta_barrier();
            first_item = false;
            // Rings (mbarrier rules):
            // raw_full / raw_empty, Stages deep: producer -> every decoder warp.
            // Rule 1 (a): all decoder warps consume every stage index, and every
            // waiter waits each phase in order. Rule 2: every decoder thread
            // arrives once after its own reads; __syncwarp is not a
            // synchronizing operation, so lane 0 cannot release for the warp.
            // dec_full / dec_empty, two tiles: decoders -> the MMA warpgroup.
            // Rule 1 (a): one consumer warpgroup takes every tile. Rule 2: every
            // MMA thread arrives after its own wgmma.wait_group 0.
            if (threadIdx.x == 0) {
                for (int s = 0; s < Stages; ++s) {
                    mbarrier_init(raw_full + s, Gather == Load::bulk ? 1 : kWarpgroup);
                    mbarrier_init(raw_empty + s, kDecoderThreads);
                }
                for (int s = 0; s < 2; ++s) {
                    mbarrier_init(dec_full + s, kDecoderThreads);
                    mbarrier_init(dec_empty + s, kWarpgroup);
                }
                fence_barrier_init();
            }
            sched.begin();
            cta_barrier();
        };

        if (threadIdx.x >= kWarpgroup) {
            do {
                // The plan's descriptor loads overlap the barrier set-up.
                const RowPlan plan = plan_swa_split<Split.swa_last>(in, row, split, args.splits);
                begin_item();
                if (!plan.bound.valid() ||
                    (plan.swa_count == 0u && !request_has_long_kv(in, plan.bound.request))) {
                    wait_prerequisite_grid();
                    if (split == 0u) {
                        zero_ctx_rows<Heads * kHeadGroups, kThreads>(
                            args.out, row, 1u, head_offset(), Heads, threadIdx.x);
                    }
                    continue;
                }
                if (threadIdx.x >= kProducerBase) {
                    producer(in, plan, row, split, args.splits, smem, raw_full, raw_empty);
                } else {
                    decoder(in, plan, row, split, args.splits, smem, raw_full, raw_empty, dec_full, dec_empty);
                }
                if (threadIdx.x < kTailThreads && tail_all(args)) {
                    named_barrier(kTailBarrier, kTailThreads);
                    Tail::template run<Reduce, Split.resident>(tail_state(args, row, split, smem, flag));
                }
            } while (sched.next(row, split));
            return;
        }

#if defined(DEEPSEEK_V41_TIMELINE)
        bool tl_first_item = true;
#endif
        do {
        RowPlan plan = plan_swa_split<Split.swa_last>(in, row, split, args.splits);
        begin_item();
        if (!plan.bound.valid() ||
            (plan.swa_count == 0u && !request_has_long_kv(in, plan.bound.request))) {
            wait_prerequisite_grid();
            allow_dependent_grid();
            if (split == 0u) {
                zero_ctx_rows<Heads * kHeadGroups, kThreads>(
                    args.out, row, 1u, head_offset(), Heads, threadIdx.x);
            }
            continue;
        }
        TRACE_POINT(threadIdx.x == 0, 1, 0);

        const int tid = threadIdx.x;
        const int warp = tid / 32;
        const int lane = tid % 32;
        const int g = lane / 4;
        const int t = lane % 4;
        const int r0 = 16 * warp + g;

        // Tables, not written by the preceding grid: read before the wait.
        auto* rope_s = reinterpret_cast<float*>(smem + kRopeOffset);
        auto* sink_s = reinterpret_cast<float*>(smem + kSinkOffset);
        if (tid < 64) rope_s[tid] = in.rope.row(plan.bound.position)[tid];
        if (tid < N) sink_s[tid] = in.sink[head_offset() + tid] * kLog2e;

        wait_prerequisite_grid();
#if defined(DEEPSEEK_V41_TIMELINE)
        // Resident schedules wait once per item; the timeline keeps one event
        // per launch, from the first item.
        if (tl_first_item) {
            DEEPSEEK_V41_TL_MARK(kSparseMla, kWaited);
            DEEPSEEK_V41_TL_MARK(kSparseMla, kTriggered);
        }
        tl_first_item = false;
#endif
        allow_dependent_grid();
        plan_long_split<Split.swa_last>(in, row, split, args.splits, plan);
        const std::uint32_t tiles = plan.tiles();
        TRACE_POINT(tid == 0, 2, 0);
        if (tid == 0) CTA_STAMP(1);
        load_q(in, row, smem + kQOffset, tid);
        fence_proxy_async_shared();
        named_barrier(kMmaBarrier, kWarpgroup);
        TRACE_POINT(tid == 0, 3, 0);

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
            m_run[j][0] = m_run[j][1] = -INFINITY;
            l_run[j][0] = l_run[j][1] = 0.0f;
        }
        auto* max_buf = reinterpret_cast<float*>(smem + kMaxOffset);
        const auto q_desc = descriptor(smem + kQOffset);
        const mma::SharedDescriptor tile_desc[2] = {descriptor(smem + kDecOffset),
                                                    descriptor(smem + kDecOffset + kTileBytes)};
        const mma::SharedDescriptor p_desc[2] = {descriptor(smem + kPOffset), descriptor(smem + kPOffset + N * 128)};

        for (std::uint32_t lt = 0; lt < tiles; ++lt) {
            const int buf = lt % 2;
            const int parity = lt % 2;
            const TileInfo tile = plan.tile(lt);
            mbarrier_wait(dec_full + buf, (lt / 2) & 1);
            __syncwarp();  // lanes leave the poll loop separately; the WGMMAs are .aligned
            TRACE_POINT(tid == 0, 4, lt);

            // S^T = K Q^T: A is the decoded tile, K-major.
            Acc s;
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) s.v[i] = 0.0f;
            wgmma::fence();
#ifdef DEEPSEEK_V41_SPARSE_MLA_ABLATE_QK
            // Timing bound for A3 only: no QK MMA at all (numerically wrong).
            if (lt > 1000000)
#endif
            #pragma unroll
            for (int ks = 0; ks < 32; ++ks) {
                const std::uint32_t offset = (ks / 4) * 8192 + (ks % 4) * 32;
                Mma::template ss<wgmma::Accumulate::add>(advance(tile_desc[buf], offset),
                                                         advance(q_desc, (ks / 4) * N * 128 + (ks % 4) * 32), s);
            }
            wgmma::commit_group();
            wgmma::wait_group<0>();
            pin(s);

            const float key_factor = tile.long_range ? kLongFactor : 1.0f;
            const float scale2 = kSoftmaxScale * kLog2e * key_factor;
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int key = r0 + (q >= 2 ? 8 : 0);
                    const bool valid = static_cast<std::uint32_t>(key) < tile.valid;
                    if constexpr (Debug) {
                        if (valid) {
                            const int head = 8 * j + 2 * t + (q & 1);
                            const std::uint32_t canonical = (tile.long_range ? plan.swa_count : 0u) + tile.first + key;
                            args.debug_logits[(static_cast<std::size_t>(row) * Heads + head) * kSparseMlaMaxKeys +
                                              canonical] = s.v[4 * j + q] * kSoftmaxScale * key_factor;
                        }
                    }
                    s.v[4 * j + q] = valid ? s.v[4 * j + q] * scale2 : -INFINITY;
                }
            }
            float warp_max[J][2];
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float v = fmaxf(s.v[4 * j + e], s.v[4 * j + 2 + e]);
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
                    warp_max[j][e] = v;
#ifndef DEEPSEEK_V41_SPARSE_MLA_ABLATE_XMAX
                    if (g == 0) max_buf[warp * N + 8 * j + 2 * t + e] = v;
#endif
                }
            }
#ifndef DEEPSEEK_V41_SPARSE_MLA_ABLATE_XMAX
            named_barrier(kMmaBarrier, kWarpgroup);
#endif
            float alpha[J][2];
            float m_use[J][2];
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
#ifdef DEEPSEEK_V41_SPARSE_MLA_ABLATE_XMAX
                    // Timing bound only: each warp's own max (numerically wrong).
                    const float v = warp_max[j][e];
#else
                    const int col = 8 * j + 2 * t + e;
                    const float v = fmaxf(fmaxf(max_buf[col], max_buf[N + col]),
                                          fmaxf(max_buf[2 * N + col], max_buf[3 * N + col]));
#endif
                    const float m_new = fmaxf(m_run[j][e], v);
                    m_use[j][e] = m_new == -INFINITY ? 0.0f : m_new;
                    alpha[j][e] = exp2f(m_run[j][e] - m_use[j][e]);
                    m_run[j][e] = m_new;
                }
            }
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
                for (int mt = 0; mt < 8; ++mt) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) o[mt].v[4 * j + q] *= alpha[j][q & 1];
                }
            }
            std::uint8_t* p_smem = smem + kPOffset + parity * N * 128;
            {
                const int qm = lane / 8;
                const int rr = lane % 8;
                #pragma unroll
                for (int j = 0; j + 1 < J; j += 2) {
                    const int n = 8 * (j + qm / 2) + rr;
                    stmatrix_x4_trans(p_smem + swizzle_chunk(n, 2 * warp + (qm % 2)), p_pack[j][0], p_pack[j][1],
                                      p_pack[j + 1][0], p_pack[j + 1][1]);
                }
                if constexpr (J % 2 == 1) {
                    const int n = 8 * (J - 1) + rr;
                    stmatrix_x2_trans(p_smem + swizzle_chunk(n, 2 * warp + (qm % 2)), p_pack[J - 1][0], p_pack[J - 1][1]);
                }
            }
            fence_proxy_async_shared();
            named_barrier(kMmaBarrier, kWarpgroup);

            // O^T += V^T P^T: A is the same tile read MN-major (dims as M).
            wgmma::fence();
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    Mma::template ss<wgmma::Accumulate::add, 1, 0>(advance(tile_desc[buf], mt * 8192 + ks * 2048),
                                                                   advance(p_desc[parity], 32 * ks), o[mt]);
                }
            }
            wgmma::commit_group();
            wgmma::wait_group<0>();
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) pin(o[mt]);
            mbarrier_arrive(dec_empty + buf);
            TRACE_POINT(tid == 0, 7, lt);
        }

        // Row sums over the four warps, then O and (m, l) to the staging.
        auto* sum_buf = reinterpret_cast<float*>(smem + kSumOffset);
        auto* ml = reinterpret_cast<float*>(smem + kMlOffset);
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
        // Decoded tile 0 is free once every decoder has finished; the last MMA
        // wait covered the tiles still in use.
        named_barrier(kMmaBarrier, kWarpgroup);
        float* staging = reinterpret_cast<float*>(smem + kDecOffset);
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 8 * j + 2 * t + e;
                if (warp == 0 && g == 0) {
                    ml[col] = m_run[j][e];
                    ml[N + col] = ((sum_buf[col] + sum_buf[N + col]) + sum_buf[2 * N + col]) + sum_buf[3 * N + col];
                }
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int d = 64 * mt + 16 * warp + g + 8 * h;
                        staging[(col * 16 + d / 32) * kGroupStride + d % 32] = o[mt].v[4 * j + 2 * h + e];
                    }
                }
            }
        }
        named_barrier(kMmaBarrier, kWarpgroup);

        TRACE_POINT(tid == 0, 5, 0);
        if (tid == 0) CTA_STAMP(2);
        if (tail_all(args)) {
            named_barrier(kTailBarrier, kTailThreads);
            TRACE_POINT(tid == 0, 8, 0);
            if (tid == 0) CTA_STAMP(3);
            Tail::template run<Reduce, Split.resident>(tail_state(args, row, split, smem, flag));
            TRACE_POINT(tid == 0, 9, 0);
            if (tid == 0) CTA_STAMP(4);
            continue;
        }
        TRACE_POINT(tid == 0, 8, 0);
        epilogue(args, row, staging, ml, rope_s, sink_s, tid);
        TRACE_POINT(tid == 0, 9, 0);
        } while (sched.next(row, split));
    }

    // Every thread of the tail takes part unless a single split keeps the
    // MMA warpgroup's own epilogue; the same test in every role.
    __device__ static bool tail_all(const KernelArguments& args) {
        return args.splits > 1 || Split.fused_tail || kCluster || Reduce == SparseMlaReduce::deferred;
    }

    __device__ static typename Tail::State tail_state(const KernelArguments& args, std::uint32_t row,
                                                      std::uint32_t split, std::uint8_t* smem, std::uint32_t* flag) {
        return {args,
                row,
                split,
                args.splits,
                reinterpret_cast<const float*>(smem + kDecOffset),
                reinterpret_cast<const float*>(smem + kMlOffset),
                reinterpret_cast<const float*>(smem + kRopeOffset),
                reinterpret_cast<const float*>(smem + kSinkOffset),
                flag,
                reinterpret_cast<float*>(smem + kDecOffset + kTileBytes)};
    }

    // One 32-dim group per thread: normalize, BF16, inverse RoPE on the last
    // 64 dims, act_quant, codes and scale to the wo_a layout.
    __device__ static void epilogue(const KernelArguments& args, std::uint32_t row, const float* staging,
                                    const float* ml, const float* rope, const float* sink2, int tid) {
        for (int group = tid; group < N * 16; group += kWarpgroup) {
            const int n = group / 16;
            const float inv = (ml[n] == -INFINITY) ? 0.0f : __frcp_rn(ml[N + n] + exp2f(sink2[n] - ml[n]));
            const float* src = staging + group * kGroupStride;
            float acc[32];
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const float4 x = *reinterpret_cast<const float4*>(src + i);
                acc[i] = x.x;
                acc[i + 1] = x.y;
                acc[i + 2] = x.z;
                acc[i + 3] = x.w;
            }
            quantize_group(args, row, group, acc, inv, rope);
        }
    }

    __device__ static void quantize_group(const KernelArguments& args, std::uint32_t row, int group,
                                          const float (&acc)[32], float inv, const float* rope) {
        constexpr std::size_t width = static_cast<std::size_t>(Heads) * kHeadGroups * kDim;
        const int n = group / 16;
        const int d0 = (group % 16) * 32;
        float v[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = __bfloat162float(__float2bfloat16_rn(acc[i] * inv));
        if (d0 >= kRopeBegin) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int pair = (d0 - kRopeBegin) / 2 + p;
                const float c = rope[pair];
                const float sn = rope[kRopePairs + pair];
                const float x = v[2 * p];
                const float y = v[2 * p + 1];
                v[2 * p] = __bfloat162float(__float2bfloat16_rn(fmaf(y, sn, x * c)));
                v[2 * p + 1] = __bfloat162float(__float2bfloat16_rn(fmaf(-x, sn, y * c)));
            }
        }
        const std::uint32_t k0 = static_cast<std::uint32_t>((head_offset() + n) * kDim + d0);
        if (args.out.bf16_raw) {
            if (args.out.ctx_bf16.data != nullptr) {
                auto* bdst = reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + k0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    bdst[i] = make_uint4(
                        pack_bf162(v[8 * i + 0], v[8 * i + 1]),
                        pack_bf162(v[8 * i + 2], v[8 * i + 3]),
                        pack_bf162(v[8 * i + 4], v[8 * i + 5]),
                        pack_bf162(v[8 * i + 6], v[8 * i + 7]));
                }
            }
            if (args.out.fp8_blk128 && args.out.ctx != nullptr) {
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
                const unsigned sub_mask = 0xfu << ((threadIdx.x & 31) & ~3);
                amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
                const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
                const float inv_s = __fdividef(1.0f, scale);
                unsigned codes[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    codes[i] = fp8x4(v[4 * i] * inv_s, v[4 * i + 1] * inv_s,
                                     v[4 * i + 2] * inv_s, v[4 * i + 3] * inv_s);
                }
                auto* dst = reinterpret_cast<uint4*>(args.out.ctx + static_cast<std::size_t>(row) * width + k0);
                dst[0] = make_uint4(codes[0], codes[1], codes[2], codes[3]);
                dst[1] = make_uint4(codes[4], codes[5], codes[6], codes[7]);
                if ((k0 & 127u) == 0u) {
                    reinterpret_cast<std::uint32_t*>(args.out.ctx_scales)[
                        static_cast<std::size_t>(k0 >> 7) * args.out.scale_rows + row] = __float_as_uint(scale);
                }
            }
            return;
        }
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const int exponent = ue8m0_exponent(amax);
        const float inverse = __uint_as_float(static_cast<unsigned>(254 - exponent) << 23);
        unsigned codes[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            codes[i] = fp8x4(v[4 * i] * inverse, v[4 * i + 1] * inverse, v[4 * i + 2] * inverse, v[4 * i + 3] * inverse);
        }
        if (args.out.ctx != nullptr) {
            auto* dst = reinterpret_cast<uint4*>(args.out.ctx + row * width + k0);
            dst[0] = make_uint4(codes[0], codes[1], codes[2], codes[3]);
            dst[1] = make_uint4(codes[4], codes[5], codes[6], codes[7]);
            args.out.ctx_scales[((k0 / 128) * args.out.scale_rows + row) * 4 + (k0 / 32) % 4] =
                static_cast<std::uint8_t>(exponent);
        }
        if (args.out.ctx_bf16.data != nullptr) {
            const float scale = __uint_as_float(static_cast<unsigned>(exponent) << 23);
            auto* bdst = reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + k0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned b[4];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned c = codes[2 * i + h];
                    const unsigned lo = cvt_e4m3x2_f16x2(c & 0xffffu);
                    const unsigned hi = cvt_e4m3x2_f16x2(c >> 16);
                    const __half2 hl = *reinterpret_cast<const __half2*>(&lo);
                    const __half2 hh = *reinterpret_cast<const __half2*>(&hi);
                    b[2 * h] = pack_bf162(__low2float(hl) * scale, __high2float(hl) * scale);
                    b[2 * h + 1] = pack_bf162(__low2float(hh) * scale, __high2float(hh) * scale);
                }
                bdst[i] = make_uint4(b[0], b[1], b[2], b[3]);
            }
        }
    }

    // ---- producer ----------------------------------------------------------------

    __device__ static void producer(const SparseMlaInputs& in, RowPlan plan, std::uint32_t row, std::uint32_t split,
                                    std::uint32_t splits, std::uint8_t* smem, std::uint64_t* full,
                                    std::uint64_t* empty) {
        gather_records<kProducerBase, Stages, Gather, Split.swa_last>(in, plan, row, split, splits, smem + kStageOffset,
                                                      reinterpret_cast<uint2*>(smem + kTableOffset), full, empty);
    }
};

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
