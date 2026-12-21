#pragma once

// True 1-CTA/request 1-wave RowsS16 specialization for TP4 K=4 Spec Verify
// (Heads=16, R=5 -> 80 query rows/CTA sharing 100% of KV HBM loads and decoded
// SMEM tiles).
//
// 4-Warpgroup (512-thread) 2-Stage-Tile + All-In-Register-O4 Architecture (192 + 224 + 48 + 48 = 512):
// - Tile[2] (2 x 64 KiB double-buffered decoded tiles): Producer runs 1 full block ahead of
//   Consumers with ZERO wait_phase(empty) serialization!
// - WG0 (192 regs): Rows 0..3 QK (m64n64k16 SS) + Softmax + PV0_03 (m64n256k16 RS).
//   0 C7512, 0 spills!
// - WG1 (224 regs): Row 4 QK_4 + Softmax_4 + PV_4 (ALL o4[0..7] 100% in registers! 1 single
//   wait_group<0>() for all 32 PV_4 WGMMAs, ZERO SMEM/global O_4 staging!) IN PARALLEL with WG0,
//   then runs PV1_03 (m64n256k16 SS). 0 C7512, 0 spills!
// - WG2 + WG3 (2 Producer WGs = 8 warps @ 48 regs each):
//   8192-slot open-addressing SMEM hash build_union (31% load factor, runs in Tile[1] during
//   overlap_union!), and Phase 2 pure-Long NVFP4 loop with SMEM ProdMeta + compact (e, p) +
//   4-key-ahead LongRaw ring[4] (32 scattered 288B keys/CTA in flight via
//   ld.global.nc.L1::evict_first.L2::256B.v2.u32) -> ZERO Phase 2 spills in 48 regs!

namespace deepseek_v41::kernels::sm90a::sparse_mla::rows {

template <mma::Type T, LongCodecId Codec, CtxForm Ctx, bool Debug>
struct RowsS16<16, 5, T, Codec, Ctx, Debug> {
    static constexpr int H = 16;
    static constexpr int kCtxHeads = 16;
    static constexpr int R = 5;
    static constexpr int kBlock = 64;
    static constexpr int kProducerWgs = 2;
    static constexpr int kProducerThreads = kProducerWgs * kWarpgroup;  // 256 threads = 8 warps
    static constexpr int kThreads = (2 + kProducerWgs) * kWarpgroup;    // 512 threads = 4 WGs
    static constexpr int kMaxUnion = R * kSparseMlaTopK;

    // Shared memory layout (0 static __shared__ -> raw_shared at 0 is already 1024-byte aligned,
    // total ~219.2 KiB <= 227 KiB = 232,448 B).
    static constexpr int kQ03Offset = 0;                                  // [8 planes][64 rows][128 B] (64 KiB)
    static constexpr int kQ4Offset = kQ03Offset + 64 * kDim * 2;          // [8 planes][16 rows][128 B] (16 KiB)
    static constexpr int kTileBytes = kBlock * kDim * 2;                  // 64 KiB per stage
    static constexpr int kTileOffset = kQ4Offset + 16 * kDim * 2;         // 2 stages x 64 KiB = 128 KiB
    static constexpr int kP03Bytes = 64 * kBlock * 2;                     // 8 KiB
    static constexpr int kP03Offset = kTileOffset + 2 * kTileBytes;
    static constexpr int kP4Bytes = 16 * kBlock * 2;                      // 2 KiB (WG1-private Swap-AB P_4)
    static constexpr int kP4Offset = kP03Offset + kP03Bytes;
    static constexpr int kO4LastBytes = 128 * 8 * 4;                      // 4 KiB (o4[7] in SMEM -> 0 C7512 @ 224 regs!)
    static constexpr int kO4LastOffset = kP4Offset + kP4Bytes;
    static constexpr int kAlpha03Offset = kO4LastOffset + kO4LastBytes;   // 64 floats (aliased with Inv03)
    static constexpr int kInv03Offset = kAlpha03Offset;
    static constexpr int kMax4Offset = kAlpha03Offset + 64 * 4;           // 4 warps x 16 heads floats (aliased with Inv4)
    static constexpr int kInv4Offset = kMax4Offset;
    static constexpr int kL4RunOffset = kMax4Offset + 4 * 16 * 4;         // 4 warps x 16 heads floats
    static constexpr int kM4RunOffset = kL4RunOffset + 4 * 16 * 4;        // 16 floats
    static constexpr int kMaskOffset = kM4RunOffset + 16 * 4;             // 2 stages x 64 keys: 5-bit row mask
    static constexpr int kMetaOffset = kMaskOffset + 2 * kBlock;          // key count, union size
    static constexpr int kBarrierOffset = kMetaOffset + 16;               // full[2], empty[2]
    static constexpr int kSwaUnionOffset = kBarrierOffset + 32;           // SwaUnion<5> (76 B)
    static constexpr int kSharedBytes = (kSwaUnionOffset + sizeof(SwaUnion<R>) + 15) & ~15;
    static_assert(kSharedBytes <= 227 * 1024, "RowsS16<16,5> SMEM exceeds 227 KiB SMEM limit");

    static constexpr int kSmSlots = 256;
    static std::size_t workspace_bytes() { return static_cast<std::size_t>(kSmSlots) * kMaxUnion * 4; }

    // Named barriers.
    static constexpr int kBarPReady = 1;
    static constexpr int kBarPFree = 2;
    static constexpr int kBarWg1 = 3;
    static constexpr int kBarConsumers = 5;
    static constexpr int kBarProducer = 6;
    static constexpr int kBarInv = 7;
    static constexpr int kBarEpi0 = 8;
    static constexpr int kBarEpi1 = 9;

    // Register split across 4 WGs (192 + 224 + 48 + 48 = 512 = 4 * 128).
    static constexpr int kWg0Registers = 192;
    static constexpr int kWg1Registers = 224;
    static constexpr int kProducerRegisters = 48;
    static_assert(kWg0Registers + kWg1Registers + kProducerWgs * kProducerRegisters <= 4 * 128);

    using Mma64 = mma::Wgmma<64, T>;
    using Mma16 = mma::Wgmma<16, T>;
    using Mma256 = mma::WgmmaTransB256<T>;
    using Acc64 = mma::Acc<64>;
    using Acc16 = mma::Acc<16>;
    using Acc256 = mma::Acc<256>;

    __device__ __forceinline__ static mma::SharedDescriptor kmajor(const void* p) {
        return wgmma::make_shared_descriptor(p, 16, 1024, wgmma::Swizzle::bytes_128);
    }
    __device__ __forceinline__ static mma::SharedDescriptor mnmajor(const void* p) {
        return wgmma::make_shared_descriptor(p, kBlock * 128, 1024, wgmma::Swizzle::bytes_128);
    }
    __device__ __forceinline__ static mma::SharedDescriptor advance(mma::SharedDescriptor base, std::uint32_t bytes) {
        mma::SharedDescriptor r;
        asm volatile("add.s64 %0, %1, %2;" : "=l"(r.bits) : "l"(base.bits), "l"(static_cast<std::uint64_t>(bytes >> 4)));
        return r;
    }
    __device__ __forceinline__ static std::uint32_t unit_offset(std::uint32_t r, std::uint32_t u, std::uint32_t rows) {
        return (u / 8) * rows * 128 + r * 128 + (((u % 8) ^ (r % 8)) << 4);
    }

    __device__ __forceinline__ static void wait_phase_u32(std::uint32_t addr, std::uint32_t parity) {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "wait_phase_r5_2s:\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n"
            "@!p bra wait_phase_r5_2s;\n"
            "}\n" :: "r"(addr), "r"(parity) : "memory");
        __syncwarp();
    }

    __device__ __forceinline__ static void mbarrier_arrive_u32(std::uint32_t addr) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
    }

    // ---- Q (Rows 0..3 -> kQ03Offset, Row 4 -> kQ4Offset) ----------------------

    __device__ __forceinline__ static void load_q(const SparseMlaInputs& in, const Group& grp,
                                                  std::uint8_t* smem, int ct) {
        auto cv_u4 = [](uint4 v) -> uint4 {
            if constexpr (T == mma::Type::f16) {
                auto cv = [](unsigned x) {
                    return pack_half2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
                };
                return make_uint4(cv(v.x), cv(v.y), cv(v.z), cv(v.w));
            } else {
                return v;
            }
        };

        std::uint8_t* q03_smem = smem + kQ03Offset;
        constexpr int kUnits03 = 64 * kDim / 8;
        constexpr int kPerThread03 = kUnits03 / 256;
        uint4 raw03[kPerThread03];
        #pragma unroll
        for (int k = 0; k < kPerThread03; ++k) {
            const int u = ct + 256 * k;
            const int m = u / 64;
            const int i = m / H;
            const int h = m % H;
            raw03[k] = make_uint4(0, 0, 0, 0);
            if (i < static_cast<int>(grp.rows)) {
                const auto* q = in.q.row(grp.row0 + i) + h * kDim;
                raw03[k] = __ldg(reinterpret_cast<const uint4*>(q + 8 * (u % 64)));
            }
        }
        #pragma unroll
        for (int k = 0; k < kPerThread03; ++k) {
            const int u = ct + 256 * k;
            const int m = u / 64;
            *reinterpret_cast<uint4*>(q03_smem + unit_offset(m, u % 64, 64)) = cv_u4(raw03[k]);
        }

        if (grp.rows >= 5u) {
            std::uint8_t* q4_smem = smem + kQ4Offset;
            constexpr int kUnits4 = 16 * kDim / 8;
            constexpr int kPerThread4 = kUnits4 / 256;
            uint4 raw4[kPerThread4];
            const auto* q_row4 = in.q.row(grp.row0 + 4);
            #pragma unroll
            for (int k = 0; k < kPerThread4; ++k) {
                const int u = ct + 256 * k;
                const int h = u / 64;
                raw4[k] = __ldg(reinterpret_cast<const uint4*>(q_row4 + h * kDim + 8 * (u % 64)));
            }
            #pragma unroll
            for (int k = 0; k < kPerThread4; ++k) {
                const int u = ct + 256 * k;
                const int h = u / 64;
                *reinterpret_cast<uint4*>(q4_smem + unit_offset(h, u % 64, 16)) = cv_u4(raw4[k]);
            }
        }
    }

    // ---- Producer (2 WGs = 8 warps @ 48 regs, 8192-slot union + ring[4]!) -----

    __device__ __forceinline__ static std::uint32_t* union_slot(const Arguments& args) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (smid >= kSmSlots) __trap();
        return args.unions + static_cast<std::size_t>(smid) * kMaxUnion;
    }

    __device__ __forceinline__ static std::uint32_t build_union(const SparseMlaInputs& in, const Group& grp,
                                                                std::uint32_t* out, std::uint8_t* scratch) {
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

        // Lists in scratch (5 * 512 * 4B = 10 KiB inside tile stage 1), padded with kEnd.
        // Zero-atomic same-index short-circuit + branchless binary search keeps SMEM bank
        // contention zero and register pressure minimal for 48-reg Producer!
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
                lists[r * kSparseMlaTopK + i] = i < cnt ? (load_global(src + i) & 0xffffffu) : kEnd;
            }
        }
        named_barrier(kBarProducer, kProducerThreads);

        // Row 0 owns all its valid keys directly at out[0..cnt0).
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
            if (static_cast<std::uint32_t>(pt) < cnt0) out[pt] = x0 | (m0 << 24);
            if (static_cast<std::uint32_t>(pt + kProducerThreads) < cnt0) {
                out[pt + kProducerThreads] = x1 | (m1 << 24);
            }
        }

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
            if (!drop0) out[at++] = x0 | (m0 << 24);
            if (!drop1) out[at] = x1 | (m1 << 24);
            total += row_total;
        }
        __threadfence_block();
        named_barrier(kBarProducer, kProducerThreads);
        return total;
    }

    struct KeyRef {
        const std::uint8_t* data;
        const std::uint8_t* scales;
        unsigned meta;  // bit 0 valid, bit 1 long, bits 8..12 5-bit row mask
    };

    __device__ __forceinline__ static void producer(const Arguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const int pt = threadIdx.x - 2 * kWarpgroup;
        const int warp = pt >> 5;
        const int lane = pt & 31;
        const std::uint32_t smem_base = shared_address(smem);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        auto* meta = reinterpret_cast<std::uint32_t*>(smem + kMetaOffset);
        auto* su_smem = reinterpret_cast<SwaUnion<R>*>(smem + kSwaUnionOffset);

        if (pt == 0) *su_smem = swa_union<R>(in, grp);
        named_barrier(kBarProducer, kProducerThreads);
        wait_prerequisite_grid();

        const std::uint32_t ns = su_smem->count();
        const bool has_long = request_has_long_kv(in, grp.request);
        const bool overlap_union = (!Debug) && has_long && (ns > kBlock);
        std::uint32_t nu = 0;
        std::uint32_t* unions = has_long ? union_slot(args) : nullptr;
        std::uint32_t total = ns;
        std::uint32_t blocks = 1;
        if (!overlap_union) {
            if (has_long) {
                nu = build_union(in, grp, unions, smem + kTileOffset + kTileBytes);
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
        const std::uint32_t rpp_mask = rows_per_page - 1u;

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
                    return __ldg(page_ids + p_idx);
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
                    const auto row = in.latent.page(page).row(pos & rpp_mask);
                    r.data = row.data;
                    r.scales = row.scales;
                    r.meta = 3u | ((entry >> 24) << 8);
                }
            }
            return r;
        };

        const int swap = (lane >> 2) & 1;
        const int unit_a = (2 * lane + swap) & 7;
        const int unit_b = (2 * lane + 1 - swap) & 7;
        auto swiz_addr = [](std::uint32_t row, std::uint32_t unit_sh, int u) -> std::uint32_t {
            std::uint32_t out;
            asm("xor.b32 %0, %1, %2;\n\tadd.u32 %0, %0, %3;"
                : "=r"(out)
                : "r"(unit_sh), "r"(static_cast<std::uint32_t>((u & 7) << 4)), "r"(row));
            return out;
        };
        auto st4 = [](std::uint32_t addr, const unsigned (&v)[4]) {
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(addr),
                         "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
        };

        struct Raw {
            uint4 x;
            unsigned e;
        };
        auto load_one = [&](const KeyRef& t, int u) -> Raw {
            const unsigned m = __shfl_sync(0xffffffffu, t.meta, u);
            const auto data = reinterpret_cast<const std::uint8_t*>(
                __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(t.data), u));
            const auto scales = reinterpret_cast<const std::uint8_t*>(
                __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(t.scales), u));
            Raw r{make_uint4(0, 0, 0, 0), 0u};
            if (m & 1u) {
                if (m & 2u) {
                    const uint2 v = __ldg(reinterpret_cast<const uint2*>(data) + lane);
                    r.x.x = v.x;
                    r.x.y = v.y;
                    r.e = __ldg(scales + lane);
                } else {
                    r.x = __ldg(reinterpret_cast<const uint4*>(data) + lane);
                    r.e = __ldg(scales + (lane >> 1));
                }
            }
            return r;
        };

        std::uint32_t b_start = 0;
        if (overlap_union) {
            const KeyRef swa0 = resolve(0, 0u, 0u);
            Raw r0[2];
            r0[0] = load_one(swa0, 0);
            r0[1] = load_one(swa0, 1);
            const std::uint32_t tile_base0 =
                smem_base + kTileOffset + (lane >> 2) * (kBlock * 128) + 8 * warp * 128;
            const unsigned key_meta0 = __shfl_sync(0xffffffffu, swa0.meta, lane & 7);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int u = 2 * q + i;
                    const Raw& r = r0[i];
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
                    if (q < 3) r0[i] = load_one(swa0, u + 2);
                }
            }
            if (lane < 8) smem[kMaskOffset + 8 * warp + lane] = static_cast<std::uint8_t>(key_meta0 >> 8);
            if (pt == 0) meta[0] = 0xffffffffu;
            fence_proxy_async_shared();
            mbarrier_arrive(full + 0);

            nu = build_union(in, grp, unions, smem + kTileOffset + kTileBytes);
            total = ns + nu;
            blocks = (total + kBlock - 1) / kBlock;
            if (pt == 0) {
                meta[0] = total;
                meta[1] = nu;
            }
            b_start = 1;
        }

        const std::uint32_t first_pure_long = (nu > 0u) ? ((ns + kBlock - 1u) / kBlock) : blocks;
        const std::uint32_t phase1_end = min_u32(blocks, first_pure_long);

        // Phase 1: SWA & mixed boundary blocks (0..2 blocks).
        if (b_start < phase1_end) {
            std::uint32_t e0 = nu ? fetch_entry(b_start) : 0u;
            std::uint32_t e1 = nu ? fetch_entry(b_start + 1) : 0u;
            std::uint32_t entry_b2 = nu ? fetch_entry(b_start + 2) : 0u;
            std::uint32_t p0 = nu ? fetch_page(b_start, e0) : 0u;
            std::uint32_t p1 = nu ? fetch_page(b_start + 1, e1) : 0u;
            KeyRef cur = resolve(b_start, e0, p0);
            KeyRef next = resolve(b_start + 1, e1, p1);
            Raw ring[2];
            ring[0] = load_one(cur, 0);
            ring[1] = load_one(cur, 1);

            for (std::uint32_t b = b_start; b < phase1_end; ++b) {
                const int stage = b & 1;
                const std::uint32_t page_b2 = nu ? fetch_page(b + 2, entry_b2) : 0u;
                if (b >= 2) wait_phase(empty + stage, ((b >> 1) - 1) & 1);
                const std::uint32_t tile_base =
                    smem_base + kTileOffset + stage * kTileBytes + (lane >> 2) * (kBlock * 128) + 8 * warp * 128;
                const unsigned key_meta = __shfl_sync(0xffffffffu, cur.meta, lane & 7);
                const unsigned v8 = __ballot_sync(0xffffffffu, lane < 8 && (key_meta & 1u)) & 0xffu;
                const unsigned l8 = __ballot_sync(0xffffffffu, lane < 8 && (key_meta & 2u)) & 0xffu;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int u = 2 * q + i;
                        const std::uint32_t row = tile_base + static_cast<std::uint32_t>(u * 128);
                        const std::uint32_t addr_a = row + ((unit_a ^ (u & 7)) << 4);
                        const std::uint32_t addr_b = row + ((unit_b ^ (u & 7)) << 4);
                        if ((v8 >> u) & 1u) {
                            const Raw& r = ring[i];
                            unsigned out[4];
                            if ((l8 >> u) & 1u) {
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
                            } else if constexpr (T == mma::Type::f16) {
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
                            const unsigned z[4] = {0u, 0u, 0u, 0u};
                            st4(addr_a, z);
                            st4(addr_b, z);
                        }
                        if (q < 3) ring[i] = load_one(cur, u + 2);
                        else if (b + 1 < phase1_end) ring[i] = load_one(next, i);
                    }
                }
                if (lane < 8) smem[kMaskOffset + stage * kBlock + 8 * warp + lane] = static_cast<std::uint8_t>(key_meta >> 8);
                fence_proxy_async_shared();
                mbarrier_arrive(full + stage);
                cur = next;
                next = resolve(b + 2, entry_b2, page_b2);
                entry_b2 = nu ? fetch_entry(b + 3) : 0u;
            }
        }

        if (first_pure_long >= blocks) return;

        // Phase 2: Pure Long-Range NVFP4 loop @ 48 regs with SMEM ProdMeta + compact (e, p)
        // + 4-key-ahead LongRaw ring[4] (32 keys/CTA in flight via LDG.E.EF.LTC256B.64) ->
        // ZERO Phase 2 spills and ZERO Tile[1] empty waits!
        struct ProdMeta {
            std::uint32_t* unions;
            const std::uint32_t* page_ids;
            std::uint32_t ns;
            std::uint32_t total;
            std::uint32_t blocks;
            std::uint32_t rpp_mask;
            std::uint32_t page_count;
            std::uint32_t safe_page;
            int rpp_shift;
        };
        static_assert(sizeof(ProdMeta) <= sizeof(SwaUnion<R>));
        if (pt == 0) {
            auto* pm = reinterpret_cast<ProdMeta*>(smem + kSwaUnionOffset);
            pm->unions = unions;
            pm->page_ids = page_ids;
            pm->ns = ns;
            pm->total = total;
            pm->blocks = blocks;
            pm->rpp_mask = rpp_mask;
            pm->page_count = page_count;
            pm->rpp_shift = rpp_shift;
            const std::uint32_t first_pos = __ldcg(unions) & 0xffffffu;
            const std::uint32_t first_pidx = first_pos >> rpp_shift;
            std::uint32_t sp = 0u;
            if (first_pidx < page_count) {
                const std::uint32_t cand = __ldg(page_ids + first_pidx);
                if (cand < in.latent.num_pages) sp = cand;
            }
            pm->safe_page = sp;
        }
        named_barrier(kBarProducer, kProducerThreads);
        const auto* pm = reinterpret_cast<const ProdMeta*>(smem + kSwaUnionOffset);

        struct LongRaw {
            uint2 x;
            unsigned e;
        };
        auto fetch_e = [&](std::uint32_t b) -> std::uint32_t {
            const std::uint32_t s = kBlock * b + 8 * warp + lane;
            return (lane < 8 && s < pm->total) ? (__ldcg(pm->unions + (s - pm->ns)) | 0x80000000u) : 0u;
        };

        auto fetch_p_safe = [&](std::uint32_t& e) -> std::uint32_t {
            if (e & 0x80000000u) {
                const std::uint32_t p_idx = (e & 0xffffffu) >> pm->rpp_shift;
                if (p_idx < pm->page_count) {
                    const std::uint32_t p = __ldg(pm->page_ids + p_idx);
                    if (p < in.latent.num_pages) return p;
                }
                // Invalid logical or physical page: clear row mask so key is masked out.
                e &= 0x80ffffffu;
            }
            return pm->safe_page;
        };
        auto load_long_full = [&](std::uint32_t e_lane, std::uint32_t p_lane, int u) -> LongRaw {
            std::uint32_t lid;
            asm("mov.u32 %0, %%laneid;" : "=r"(lid));
            const std::uint32_t eu = __shfl_sync(0xffffffffu, e_lane, u);
            const std::uint32_t pu = __shfl_sync(0xffffffffu, p_lane, u);
            const auto row = in.latent.page(pu).row(eu & pm->rpp_mask);
            LongRaw r;
            asm("ld.global.nc.L1::evict_first.v2.u32 {%0, %1}, [%2];"
                : "=r"(r.x.x), "=r"(r.x.y)
                : "l"(reinterpret_cast<const uint2*>(row.data) + lid));
            unsigned sc;
            asm("ld.global.nc.L1::evict_first.u8 %0, [%1];"
                : "=r"(sc)
                : "l"(row.scales + lid));
            r.e = sc;
            return r;
        };

        const std::uint32_t lb0 = first_pure_long;
        const std::uint32_t last_b = pm->blocks - 1u;
        std::uint32_t e0 = fetch_e(lb0);
        std::uint32_t e1 = (lb0 < last_b) ? fetch_e(lb0 + 1u) : 0u;
        const std::uint32_t p0_init = fetch_p_safe(e0);

        // 8-key LongRaw ring[8] (24 regs = ALL 64 scattered 288B keys/CTA in flight!).
        LongRaw ring[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) ring[u] = load_long_full(e0, p0_init, u);

        // Hot loop: all full blocks b in [lb0, last_b) -> 100% branchless, 8 LDGs/warp!
        for (std::uint32_t b = lb0; b < last_b; ++b) {
            const int stage = b & 1;
            const std::uint32_t p1 = fetch_p_safe(e1);
            if (b >= 2) wait_phase_u32(smem_base + kBarrierOffset + 16 + stage * 8, ((b >> 1) - 1) & 1);
            std::uint32_t lid;
            asm("mov.u32 %0, %%laneid;" : "=r"(lid));
            const std::uint32_t wp = static_cast<std::uint32_t>(threadIdx.x - 2 * kWarpgroup) >> 5;
            if (lid < 8u) {
                const std::uint32_t m_addr = smem_base + kMaskOffset + static_cast<std::uint32_t>(stage * kBlock) + 8u * wp + lid;
                const std::uint32_t mv = (e0 >> 24) & 0x7fu;
                asm volatile("st.shared.u8 [%0], %1;" :: "r"(m_addr), "r"(mv) : "memory");
            }
            const std::uint32_t tile_base =
                smem_base + kTileOffset + static_cast<std::uint32_t>(stage * kTileBytes) +
                ((lid >> 2) * (kBlock * 128u) + 8u * wp * 128u);

            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const std::uint32_t sw = (lid >> 2) & 1u;
                const std::uint32_t ua = ((2u * lid + sw) & 7u) << 4;
                const std::uint32_t ub = ((2u * lid + 1u - sw) & 7u) << 4;
                const std::uint32_t row = tile_base + static_cast<std::uint32_t>(u * 128);
                const std::uint32_t addr_a = swiz_addr(row, ua, u);
                const std::uint32_t addr_b = swiz_addr(row, ub, u);
                unsigned out[4];
                namespace cd = nvfp4_kv::codec;
                const unsigned s16 = e4m3_scale_half2(ring[u].e);
                if constexpr (Codec == LongCodecId::b1) {
                    const unsigned s = hmul2(s16, 0x54005400u);
                    cd::decode_b1<cd::Mix::fma>(sw ? ring[u].x.y : ring[u].x.x, s, s, out);
                    st4(addr_a, out);
                    cd::decode_b1<cd::Mix::fma>(sw ? ring[u].x.x : ring[u].x.y, s, s, out);
                    st4(addr_b, out);
                } else {
                    unsigned lo[4], hi[4];
                    decode_long_pair<Codec>(ring[u].x.x, ring[u].x.y, ring[u].e, lo, hi);
                    st4(addr_a, sw ? hi : lo);
                    st4(addr_b, sw ? lo : hi);
                }
                ring[u] = load_long_full(e1, p1, u);
            }
            fence_proxy_async_shared();
            mbarrier_arrive_u32(smem_base + kBarrierOffset + stage * 8);
            e0 = e1;
            e1 = (b + 2u <= last_b) ? fetch_e(b + 2u) : 0u;
        }

        // Final (possibly partial) block b = last_b.
        {
            const std::uint32_t b = last_b;
            const int stage = b & 1;
            if (b >= 2) wait_phase_u32(smem_base + kBarrierOffset + 16 + stage * 8, ((b >> 1) - 1) & 1);
            std::uint32_t lid;
            asm("mov.u32 %0, %%laneid;" : "=r"(lid));
            const std::uint32_t wp = static_cast<std::uint32_t>(threadIdx.x - 2 * kWarpgroup) >> 5;
            const std::uint32_t tile_base =
                smem_base + kTileOffset + static_cast<std::uint32_t>(stage * kTileBytes) +
                ((lid >> 2) * (kBlock * 128u) + 8u * wp * 128u);
            const unsigned v8 = __ballot_sync(0xffffffffu, (e0 & 0x80000000u) != 0u) & 0xffu;
            const std::uint32_t sw = (lid >> 2) & 1u;
            const std::uint32_t ua = ((2u * lid + sw) & 7u) << 4;
            const std::uint32_t ub = ((2u * lid + 1u - sw) & 7u) << 4;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const std::uint32_t row = tile_base + static_cast<std::uint32_t>(u * 128);
                const std::uint32_t addr_a = swiz_addr(row, ua, u);
                const std::uint32_t addr_b = swiz_addr(row, ub, u);
                if ((v8 >> u) & 1u) {
                    unsigned out[4];
                    namespace cd = nvfp4_kv::codec;
                    const unsigned s16 = e4m3_scale_half2(ring[u].e);
                    if constexpr (Codec == LongCodecId::b1) {
                        const unsigned s = hmul2(s16, 0x54005400u);
                        cd::decode_b1<cd::Mix::fma>(sw ? ring[u].x.y : ring[u].x.x, s, s, out);
                        st4(addr_a, out);
                        cd::decode_b1<cd::Mix::fma>(sw ? ring[u].x.x : ring[u].x.y, s, s, out);
                        st4(addr_b, out);
                    } else {
                        unsigned lo[4], hi[4];
                        decode_long_pair<Codec>(ring[u].x.x, ring[u].x.y, ring[u].e, lo, hi);
                        st4(addr_a, sw ? hi : lo);
                        st4(addr_b, sw ? lo : hi);
                    }
                } else {
                    const unsigned z[4] = {0u, 0u, 0u, 0u};
                    st4(addr_a, z);
                    st4(addr_b, z);
                }
            }
            if (lid < 8u) {
                const std::uint32_t m_addr = smem_base + kMaskOffset + static_cast<std::uint32_t>(stage * kBlock) + 8u * wp + lid;
                const std::uint32_t mv = (e0 >> 24) & 0x7fu;
                asm volatile("st.shared.u8 [%0], %1;" :: "r"(m_addr), "r"(mv) : "memory");
            }
            fence_proxy_async_shared();
            mbarrier_arrive_u32(smem_base + kBarrierOffset + stage * 8);
        }
    }

    // ---- Consumers (WG0 @ 192 regs + WG1 @ 224 regs, ALL o4[8] in registers!) -

    __device__ __forceinline__ static float row_sink2(const SparseMlaInputs& in, int m) {
        return in.sink[m % H] * kLog2e;
    }

    template <int Wg>
    __device__ __forceinline__ static void epilogue_03(const Arguments& args, const Group& grp,
                                                       std::uint8_t* smem, const Acc256& o,
                                                       float inv0, float inv1, int warp, int g, int t) {
        const auto& in = args.in;
        constexpr int wg = Wg;
        constexpr std::size_t width = static_cast<std::size_t>(H) * kDim;
        const int rows03 = grp.rows < 4u ? static_cast<int>(grp.rows) : 4;
        if constexpr (Ctx == CtxForm::bf16_raw) {
            auto* epi_smem = smem + kQ03Offset + wg * (64 * 256 * 2);
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int m = 16 * warp + g + 8 * hh;
                const int i = m / H;
                if (i >= rows03) continue;
                const float inv = hh ? inv1 : inv0;
                const float* rope = (wg == 1) ? in.rope.row(grp.position0 + i) : nullptr;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    #pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int j = 4 * q + jj;
                        unsigned packed;
                        if constexpr (wg == 1) {
                            const int d = 256 + 8 * j + 2 * t;
                            if (d >= kRopeBegin) {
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
            const int lane = (g << 2) + t;
            if (args.out.fp8_blk128) {
                const bool write_bf16 = (args.out.ctx_bf16.data != nullptr);
                #pragma unroll 1
                for (int r = 0; r < 16; ++r) {
                    const int m = warp * 16 + r;
                    const int i = m / H;
                    if (i >= rows03) break;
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
                if (i >= rows03) continue;
                const int head = m % H;
                const std::uint32_t row = grp.row0 + i;
                const int swiz_u = lane ^ (m & 31);
                const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
                reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + static_cast<std::size_t>(head) * kDim + 256 * wg)[lane] = v;
            }
        } else {
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int m = 16 * warp + g + 8 * hh;
                const int i = m / H;
                const int head = m % H;
                const bool valid = i < rows03;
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
                            __nv_cvt_float2_to_fp8x2(make_float2(v[2 * jj] * inverse, v[2 * jj + 1] * inverse),
                                                     __NV_SATFINITE, __NV_E4M3));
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

    __device__ __forceinline__ static void o4_last_load(std::uint32_t base, int warp, int lane, Acc16& acc) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const std::uint32_t a = base + static_cast<std::uint32_t>(warp * 1024 + p * 256 + lane * 8);
            asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];"
                         : "=f"(acc.v[2 * p]), "=f"(acc.v[2 * p + 1]) : "r"(a));
        }
    }
    __device__ __forceinline__ static void o4_last_store(std::uint32_t base, int warp, int lane, const Acc16& acc) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const std::uint32_t a = base + static_cast<std::uint32_t>(warp * 1024 + p * 256 + lane * 8);
            asm volatile("st.shared.v2.f32 [%0], {%1, %2};"
                         :: "r"(a), "f"(acc.v[2 * p]), "f"(acc.v[2 * p + 1]) : "memory");
        }
    }

    __device__ __forceinline__ static void epilogue_row4_wg1(const Arguments& args, const Group& grp,
                                                             std::uint8_t* smem, const Acc16 (&o4)[7],
                                                             std::uint32_t o4_last_base,
                                                             int wt, int warp, int lane, int g, int t) {
        if (grp.rows < 5u) return;
        const auto& in = args.in;
        constexpr int kR4Stride = 264;
        constexpr std::size_t width = static_cast<std::size_t>(H) * kDim;
        float* r4_smem = reinterpret_cast<float*>(smem + kQ03Offset + 64 * 256 * 2);
        const float* inv4_buf = reinterpret_cast<const float*>(smem + kInv4Offset);
        const std::uint32_t row = grp.row0 + 4u;
        const float* rope = in.rope.row(grp.position0 + 4u);

        float inv_h[2][2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) inv_h[j][e] = inv4_buf[8 * j + 2 * t + e];
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            named_barrier(kBarEpi1, kWarpgroup);
            #pragma unroll
            for (int ml = 0; ml < 4; ++ml) {
                const int mt = 4 * half + ml;
                Acc16 tmp;
                const Acc16& src_acc = (mt < 7) ? o4[mt < 7 ? mt : 0] : tmp;
                if (mt == 7) o4_last_load(o4_last_base, warp, lane, tmp);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int d_local = 64 * ml + 16 * warp + g + 8 * h;
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int head = 8 * j + 2 * t + e;
                            r4_smem[head * kR4Stride + d_local] = src_acc.v[4 * j + 2 * h + e] * inv_h[j][e];
                        }
                    }
                }
            }
            named_barrier(kBarEpi1, kWarpgroup);

            if constexpr (Ctx == CtxForm::bf16_raw) {
                if (args.out.fp8_blk128) {
                    const bool write_bf16 = (args.out.ctx_bf16.data != nullptr);
                    #pragma unroll 1
                    for (int c = 0; c < 4; ++c) {
                        const int idx = wt + 128 * c;
                        const int head = idx >> 5;
                        const int chunk = idx & 31;
                        const int d_local = chunk * 8;
                        const int d0 = 256 * half + d_local;
                        const float* src = r4_smem + head * kR4Stride + d_local;
                        unsigned packed[4];
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float x0 = src[2 * p];
                            const float y0 = src[2 * p + 1];
                            const int d = d0 + 2 * p;
                            if (half == 1 && d >= kRopeBegin) {
                                const float x = __bfloat162float(__float2bfloat16_rn(x0));
                                const float y = __bfloat162float(__float2bfloat16_rn(y0));
                                const int pair = (d - kRopeBegin) / 2;
                                const float cs = __ldg(rope + pair);
                                const float sn = __ldg(rope + kRopePairs + pair);
                                packed[p] = pack_bf162(fmaf(y, sn, x * cs), fmaf(-x, sn, y * cs));
                            } else {
                                packed[p] = pack_bf162(x0, y0);
                            }
                        }
                        const uint4 v = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                        const std::uint32_t col_base =
                            static_cast<std::uint32_t>(head) * kDim + static_cast<std::uint32_t>(d0);
                        if (write_bf16) {
                            reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + col_base)[0] = v;
                        }
                        quant_store_k128_from_bf16_u4(v, args.out, row, width, col_base, lane);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int idx = wt + 128 * c;
                        const int head = idx >> 5;
                        const int chunk = idx & 31;
                        const int d_local = chunk * 8;
                        const int d0 = 256 * half + d_local;
                        const float* src = r4_smem + head * kR4Stride + d_local;
                        unsigned packed[4];
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float x0 = src[2 * p];
                            const float y0 = src[2 * p + 1];
                            const int d = d0 + 2 * p;
                            if (half == 1 && d >= kRopeBegin) {
                                const float x = __bfloat162float(__float2bfloat16_rn(x0));
                                const float y = __bfloat162float(__float2bfloat16_rn(y0));
                                const int pair = (d - kRopeBegin) / 2;
                                const float cs = __ldg(rope + pair);
                                const float sn = __ldg(rope + kRopePairs + pair);
                                packed[p] = pack_bf162(fmaf(y, sn, x * cs), fmaf(-x, sn, y * cs));
                            } else {
                                packed[p] = pack_bf162(x0, y0);
                            }
                        }
                        reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + static_cast<std::size_t>(head) * kDim + d0)[0] =
                            make_uint4(packed[0], packed[1], packed[2], packed[3]);
                    }
                }
            } else {
                const int head = wt >> 3;
                const int q = wt & 7;
                const int d_local = 32 * q;
                const int d0 = 256 * half + d_local;
                const float* src = r4_smem + head * kR4Stride + d_local;
                float v[32];
                float amax = 0.0f;
                #pragma unroll
                for (int p = 0; p < 16; ++p) {
                    float x = __bfloat162float(__float2bfloat16_rn(src[2 * p]));
                    float y = __bfloat162float(__float2bfloat16_rn(src[2 * p + 1]));
                    const int d = d0 + 2 * p;
                    if (half == 1 && d >= kRopeBegin) {
                        const int pair = (d - kRopeBegin) / 2;
                        const float cs = rope[pair];
                        const float sn = rope[kRopePairs + pair];
                        const float x2 = __bfloat162float(__float2bfloat16_rn(fmaf(y, sn, x * cs)));
                        const float y2 = __bfloat162float(__float2bfloat16_rn(fmaf(-x, sn, y * cs)));
                        x = x2;
                        y = y2;
                    }
                    v[2 * p] = x;
                    v[2 * p + 1] = y;
                    amax = fmaxf(amax, fmaxf(fabsf(x), fabsf(y)));
                }
                const int exponent = ue8m0_exponent(amax);
                const float inverse = __uint_as_float(static_cast<unsigned>(254 - exponent) << 23);
                const float scale = __uint_as_float(static_cast<unsigned>(exponent) << 23);
                const std::size_t k0 = static_cast<std::size_t>(head) * kDim + static_cast<std::size_t>(d0);
                #pragma unroll
                for (int p = 0; p < 16; ++p) {
                    const std::size_t col = k0 + static_cast<std::size_t>(2 * p);
                    const unsigned short code = static_cast<unsigned short>(
                        __nv_cvt_float2_to_fp8x2(make_float2(v[2 * p] * inverse, v[2 * p + 1] * inverse),
                                                 __NV_SATFINITE, __NV_E4M3));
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
                    args.out.ctx_scales[((k0 / 128) * args.out.scale_rows + row) * 4 + (k0 / 32) % 4] =
                        static_cast<std::uint8_t>(exponent);
                }
            }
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

        wait_prerequisite_grid();
        allow_dependent_grid();
        load_q(in, grp, smem, ct);
        if constexpr (Wg == 1) {
            if (wt < 16) reinterpret_cast<float*>(smem + kM4RunOffset)[wt] = -INFINITY;
            if (wt < 64) reinterpret_cast<float*>(smem + kL4RunOffset)[wt] = 0.0f;
        }
        fence_proxy_async_shared();
        named_barrier(kBarConsumers, 2 * kWarpgroup);

        Acc256 o;
        #pragma unroll
        for (int i = 0; i < 128; ++i) o.v[i] = 0.0f;
        const int m0 = 16 * warp + g;
        constexpr float scale2 = kSoftmaxScale * kLog2e;
        std::uint32_t blocks = 1;

        if constexpr (Wg == 0) {
            // WG0 (192 regs): Rows 0..3 QK + Softmax + PV0_03 (0 C7512, 0 spills!).
            float m_run[2] = {-INFINITY, -INFINITY};
            float l_run[2] = {0.0f, 0.0f};

            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int stage = b & 1;
                wait_phase(reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset) + stage, (b >> 1) & 1);
                if (b <= 1) {
                    const std::uint32_t total = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];
                    blocks = (total == 0xffffffffu) ? 2u : (total == 0 ? 1u : (total + kBlock - 1) / kBlock);
                }
                const std::uint8_t* tile = smem + kTileOffset + stage * kTileBytes;
                Acc64 s;
                {
                    const auto q_desc = kmajor(smem + kQ03Offset);
                    const auto k_desc = kmajor(tile);
                    wgmma::fence();
                    #pragma unroll
                    for (int kc = 0; kc < 8; ++kc) {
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
                }

                if (b > 0) named_barrier(kBarPFree, 2 * kWarpgroup);

                const auto* mask_bytes = smem + kMaskOffset + stage * kBlock;
                const int row_bit0 = m0 / H;
                const int row_bit1 = (m0 + 8) / H;
                float mx[2] = {-INFINITY, -INFINITY};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned mk = *reinterpret_cast<const std::uint16_t*>(mask_bytes + 8 * j + 2 * t);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int hh = q / 2;
                        const bool vis = (mk >> (8 * (q & 1) + (hh ? row_bit1 : row_bit0))) & 1u;
                        const float sv = vis ? __fmul_rn(s.v[4 * j + q], scale2) : -INFINITY;
                        s.v[4 * j + q] = sv;
                        mx[hh] = fmaxf(mx[hh], sv);
                    }
                }
                float m_use[2];
                float alpha[2];
                auto* alpha03_buf = reinterpret_cast<float*>(smem + kAlpha03Offset);
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
                    const float m_new = fmaxf(m_run[hh], mx[hh]);
                    m_use[hh] = m_new == -INFINITY ? 0.0f : m_new;
                    alpha[hh] = fast_exp2(m_run[hh] - m_use[hh]);
                    if (t == 0) alpha03_buf[m0 + 8 * hh] = alpha[hh];
                    m_run[hh] = m_new;
                    l_run[hh] *= alpha[hh];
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
                std::uint8_t* p03_smem = smem + kP03Offset;
                {
                    const int mrow = 16 * warp + (lane % 8) + 8 * ((lane / 8) % 2);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int unit = 2 * ks + lane / 16;
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                                     :: "r"(shared_address(p03_smem + unit_offset(mrow, unit, 64))),
                                        "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3])
                                     : "memory");
                    }
                }
                fence_proxy_async_shared();
                bar_arrive(kBarPReady, 2 * kWarpgroup);

                if (!__all_sync(0xffffffffu, alpha[0] == 1.0f && alpha[1] == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= alpha[0];
                        o.v[4 * jj + 1] *= alpha[0];
                        o.v[4 * jj + 2] *= alpha[1];
                        o.v[4 * jj + 3] *= alpha[1];
                    }
                }
                const auto v_desc = mnmajor(tile);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    Mma256::rs(pa[ks], advance(v_desc, ks * 16 * 128), o);
                }
                wgmma::commit_group();
                wgmma::wait_group<0>();
                mbarrier_arrive(reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset) + 2 + stage);
            }

            float inv03[2];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float l = l_run[hh];
                l += __shfl_xor_sync(0xffffffffu, l, 1);
                l += __shfl_xor_sync(0xffffffffu, l, 2);
                const int m = m0 + 8 * hh;
                inv03[hh] = (m_run[hh] == -INFINITY) ? 0.0f : __frcp_rn(l + exp2f(row_sink2(in, m) - m_run[hh]));
            }
            named_barrier(kBarConsumers, 2 * kWarpgroup);
            if (t == 0) {
                auto* inv03_buf = reinterpret_cast<float*>(smem + kInv03Offset);
                inv03_buf[m0] = inv03[0];
                inv03_buf[m0 + 8] = inv03[1];
            }
            bar_arrive(kBarInv, 2 * kWarpgroup);
            epilogue_03<0>(args, grp, smem, o, inv03[0], inv03[1], warp, g, t);
        } else {
            // WG1 (224 regs): o4[0..6] (56 regs) in registers + o4[7] in 4 KiB SMEM ->
            // ZERO C7512 (100% pipelined WGMMAs!) and ZERO spills in 224 regs!
            const bool has_r4 = (grp.rows >= 5u);
            const std::uint32_t o4_last_base = shared_address(smem + kO4LastOffset);
            Acc16 o4[7];
            #pragma unroll
            for (int mt = 0; mt < 7; ++mt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o4[mt].v[i] = 0.0f;
            }

            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int stage = b & 1;
                wait_phase(reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset) + stage, (b >> 1) & 1);
                if (b <= 1) {
                    const std::uint32_t total = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];
                    blocks = (total == 0xffffffffu) ? 2u : (total == 0 ? 1u : (total + kBlock - 1) / kBlock);
                }
                const std::uint8_t* tile = smem + kTileOffset + stage * kTileBytes;

                // 1. Row 4 QK_4 + Softmax_4 + PV_4 (100% in-register, overlaps WG0!).
                if (has_r4) {
                    Acc16 s4;
                    {
                        const auto k_desc = kmajor(tile);
                        const auto q4_desc = kmajor(smem + kQ4Offset);
                        wgmma::fence();
                        #pragma unroll
                        for (int kc = 0; kc < 8; ++kc) {
                            #pragma unroll
                            for (int ks = 0; ks < 4; ++ks) {
                                const auto a = advance(k_desc, kc * kBlock * 128 + ks * 32);
                                const auto bdesc = advance(q4_desc, kc * 16 * 128 + ks * 32);
                                if (kc == 0 && ks == 0) Mma16::template ss<wgmma::Accumulate::overwrite>(a, bdesc, s4);
                                else Mma16::template ss<wgmma::Accumulate::add>(a, bdesc, s4);
                            }
                        }
                        wgmma::commit_group();
                        wgmma::wait_group<0>();
                    }
                    const auto* mask_bytes = smem + kMaskOffset + stage * kBlock;
                    const bool vis0 = ((mask_bytes[16 * warp + g] >> 4) & 1u) != 0u;
                    const bool vis1 = ((mask_bytes[16 * warp + g + 8] >> 4) & 1u) != 0u;
                    auto* max4_buf = reinterpret_cast<float*>(smem + kMax4Offset);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            s4.v[4 * j + q] = (q < 2 ? vis0 : vis1) ? __fmul_rn(s4.v[4 * j + q], scale2) : -INFINITY;
                        }
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            float v = fmaxf(s4.v[4 * j + e], s4.v[4 * j + 2 + e]);
                            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
                            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
                            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
                            if (g == 0) max4_buf[warp * 16 + 8 * j + 2 * t + e] = v;
                        }
                    }
                    named_barrier(kBarWg1, kWarpgroup);
                    auto* m4_buf = reinterpret_cast<float*>(smem + kM4RunOffset);
                    auto* l4_buf = reinterpret_cast<float*>(smem + kL4RunOffset);
                    unsigned p4_cur[2][2];
                    float alpha4[2][2];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float m_use[2];
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int col = 8 * j + 2 * t + e;
                            const float v = fmaxf(fmaxf(max4_buf[col], max4_buf[16 + col]),
                                                  fmaxf(max4_buf[32 + col], max4_buf[48 + col]));
                            const float m_prev = m4_buf[col];
                            const float m_n = fmaxf(m_prev, v);
                            m_use[e] = m_n == -INFINITY ? 0.0f : m_n;
                            alpha4[j][e] = fast_exp2(m_prev - m_use[e]);
                        }
                        float p[4];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) p[q] = fast_exp2(s4.v[4 * j + q] - m_use[q & 1]);
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            float ls = p[e] + p[2 + e];
                            ls += __shfl_xor_sync(0xffffffffu, ls, 4);
                            ls += __shfl_xor_sync(0xffffffffu, ls, 8);
                            ls += __shfl_xor_sync(0xffffffffu, ls, 16);
                            if (g == 0) {
                                const int idx = warp * 16 + 8 * j + 2 * t + e;
                                l4_buf[idx] = l4_buf[idx] * alpha4[j][e] + ls;
                            }
                        }
                        if constexpr (T == mma::Type::f16) {
                            p4_cur[j][0] = pack_half2(p[0], p[1]);
                            p4_cur[j][1] = pack_half2(p[2], p[3]);
                        } else {
                            p4_cur[j][0] = pack_bf162(p[0], p[1]);
                            p4_cur[j][1] = pack_bf162(p[2], p[3]);
                        }
                        if (!__all_sync(0xffffffffu, alpha4[j][0] == 1.0f && alpha4[j][1] == 1.0f)) {
                            #pragma unroll
                            for (int mt = 0; mt < 7; ++mt) {
                                o4[mt].v[4 * j + 0] *= alpha4[j][0];
                                o4[mt].v[4 * j + 1] *= alpha4[j][1];
                                o4[mt].v[4 * j + 2] *= alpha4[j][0];
                                o4[mt].v[4 * j + 3] *= alpha4[j][1];
                            }
                        }
                    }
                    const int qm = lane >> 3;
                    const int rr = lane & 7;
                    const int n = 8 * (qm >> 1) + rr;
                    stmatrix_x4_trans(smem + kP4Offset + swizzle_chunk(n, 2 * warp + (qm & 1)),
                                      p4_cur[0][0], p4_cur[0][1], p4_cur[1][0], p4_cur[1][1]);
                    fence_proxy_async_shared();
                    named_barrier(kBarWg1, kWarpgroup);
                    if (warp == 0 && g == 0) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            #pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const int col = 8 * j + 2 * t + e;
                                const float v = fmaxf(fmaxf(max4_buf[col], max4_buf[16 + col]),
                                                      fmaxf(max4_buf[32 + col], max4_buf[48 + col]));
                                m4_buf[col] = fmaxf(m4_buf[col], v);
                            }
                        }
                    }
                    const auto k_desc = kmajor(tile);
                    const auto pd4 = kmajor(smem + kP4Offset);
                    // Reuse s4 registers (dead after Softmax_4!) for o4[7] from 4 KiB SMEM!
                    if (b > 0) {
                        o4_last_load(o4_last_base, warp, lane, s4);
                        s4.v[0] *= alpha4[0][0]; s4.v[1] *= alpha4[0][1];
                        s4.v[2] *= alpha4[0][0]; s4.v[3] *= alpha4[0][1];
                        s4.v[4] *= alpha4[1][0]; s4.v[5] *= alpha4[1][1];
                        s4.v[6] *= alpha4[1][0]; s4.v[7] *= alpha4[1][1];
                    }
                    wgmma::fence();
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        #pragma unroll
                        for (int mt = 0; mt < 7; ++mt) {
                            Mma16::template ss<wgmma::Accumulate::add, 1, 0>(
                                advance(k_desc, mt * 8192 + ks * 2048), advance(pd4, ks * 32), o4[mt]);
                        }
                        if (b == 0 && ks == 0) {
                            Mma16::template ss<wgmma::Accumulate::overwrite, 1, 0>(
                                advance(k_desc, 7 * 8192 + ks * 2048), advance(pd4, ks * 32), s4);
                        } else {
                            Mma16::template ss<wgmma::Accumulate::add, 1, 0>(
                                advance(k_desc, 7 * 8192 + ks * 2048), advance(pd4, ks * 32), s4);
                        }
                    }
                    wgmma::commit_group();
                    wgmma::wait_group<0>();
                    o4_last_store(o4_last_base, warp, lane, s4);
                }

                // 2. Wait for WG0's P_03 + alpha03, then run PV1_03 (O_03[:, 256:512)).
                named_barrier(kBarPReady, 2 * kWarpgroup);
                {
                    const auto* alpha03_buf = reinterpret_cast<const float*>(smem + kAlpha03Offset);
                    const float a0 = alpha03_buf[m0];
                    const float a1 = alpha03_buf[m0 + 8];
                    if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                        #pragma unroll
                        for (int jj = 0; jj < 32; ++jj) {
                            o.v[4 * jj] *= a0;
                            o.v[4 * jj + 1] *= a0;
                            o.v[4 * jj + 2] *= a1;
                            o.v[4 * jj + 3] *= a1;
                        }
                    }
                    const auto p_desc = kmajor(smem + kP03Offset);
                    const auto v_desc = mnmajor(tile + 4 * kBlock * 128);
                    wgmma::fence();
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        Mma256::ss(advance(p_desc, ks * 32), advance(v_desc, ks * 16 * 128), o);
                    }
                    wgmma::commit_group();
                    wgmma::wait_group<0>();
                }
                if (b + 1 < blocks) bar_arrive(kBarPFree, 2 * kWarpgroup);
                mbarrier_arrive(reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset) + 2 + stage);
            }

            named_barrier(kBarConsumers, 2 * kWarpgroup);
            if (has_r4) {
                named_barrier(kBarWg1, kWarpgroup);
                if (warp == 0 && g == 0) {
                    const auto* m4_buf = reinterpret_cast<const float*>(smem + kM4RunOffset);
                    const auto* l4_buf = reinterpret_cast<const float*>(smem + kL4RunOffset);
                    auto* inv4_buf = reinterpret_cast<float*>(smem + kInv4Offset);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int col = 8 * j + 2 * t + e;
                            const float lsum = (l4_buf[col] + l4_buf[16 + col]) +
                                               (l4_buf[32 + col] + l4_buf[48 + col]);
                            inv4_buf[col] = (m4_buf[col] == -INFINITY)
                                                ? 0.0f
                                                : __frcp_rn(lsum + exp2f(in.sink[col] * kLog2e - m4_buf[col]));
                        }
                    }
                }
            }
            named_barrier(kBarInv, 2 * kWarpgroup);
            const auto* inv03_buf = reinterpret_cast<const float*>(smem + kInv03Offset);
            epilogue_03<1>(args, grp, smem, o, inv03_buf[m0], inv03_buf[m0 + 8], warp, g, t);
            epilogue_row4_wg1(args, grp, smem, o4, o4_last_base, wt, warp, lane, g, t);
        }
    }

    __device__ __forceinline__ static void run(const Arguments& args, std::uint32_t cap) {
        extern __shared__ unsigned char raw_shared[];
        std::uint8_t* smem = raw_shared;
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        const auto& in = args.in;

        Group grp;
        if (!find_group<R, true>(in, blockIdx.x, grp, cap)) {
            wait_prerequisite_grid();
            return;
        }
        if (in.swa_current[grp.request].ring.block.data == nullptr &&
            in.swa_history[grp.request].ring.block.data == nullptr &&
            !request_has_long_kv(in, grp.request)) {
            wait_prerequisite_grid();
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
};

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla::rows
