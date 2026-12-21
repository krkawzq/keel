#pragma once

// Decode routed experts for small T (rows <= 8), fused persistent form with a short phase-1 -> phase-2 junction.
// Same B1 main loop, weight packing, activation modes and outputs as fp4_moe; the work
// assignment and the hand-offs differ:
//
// phase 1 (w13) whole w13 tiles are assigned to CTAs, not to warpgroups: CTA c takes tiles c, c + grid, ...
// and the CTA's WGS consumer warpgroups ("workers") split each tile's K windows. The workers
// of a CTA reduce the tile through shared memory in worker order (CTA named barrier), so a tile
// completes without a global-memory hop. Only the last, partial round of tiles (r = tiles % grid
// of them) is split further across S = grid / r CTAs (K segments) so that every SM streams; the
// segments publish FP32 partials and the last arrival adds them in segment order (fixed order,
// no float atomics). The tile's epilogue (clamp, SwiGLU, routing weight, h quantized per 32
// channels) is done by one worker of the completing CTA, rotating over items.
// phase 2 (w2) as fp4_moe: (virtual expert, 64-row output tile) chunks taken dynamically from a global
// counter; the weight-stream warp issues the chunk's weight blocks, waits for the expert's ready
// counter, then gathers h and its UE8M0 scales (cp.async, converted by the consumer).
// MMA fp4_moe's B1 block loop with the wgmma batch KB as a parameter: with three workers the
// consumers have 152 registers, and KB = 8 makes ptxas serialize every wgmma (C7512); KB = 4
// keeps them pipelined.
// gather x (gather mode) the weight-stream warp copies the chunk rows of x and their UE8M0 bytes with
// cp.async next to the weights; the MMA reads the scale bytes directly, so the warp never waits
// on a global load before publishing a block.
// exit the counter restore is elected among the weight-stream warps after their last ready poll,
// so the consumers leave right after their last stores.
// routing one round of independent loads (count, active list, every expert's count and offset, the
// sorted slots and routing weights of all rows * top_k slots), then per-virtual-expert column
// tables in shared memory (sorted position, routing weight, token row), so neither the tile
// epilogue nor the x gather reads routing data from global memory again.
//
// rows <= NT = 8, so every active expert is one virtual expert (A = num_active <= rows * top_k).
// Every CTA is resident (grid <= SMs); phase-2 waits depend only on phase-1 work, which never waits on phase 2,
// and the split-tile reduction is done by the last arrival (no waiting).
//
// mbarrier rings and barriers:
// full/empty[k][RING] worker k's weight ring, both phases in one sequence j. Producer: warp k of the producer
// warpgroup (lane 0 bulk copy + expect_tx; in gather mode also 32 cp.async noinc arrivals
// after the row and scale copies and 32 plain arrivals, kFullArrivals = 65). One consumer, worker k's
// warpgroup, whose 128 threads wait every j in order: rule 1 (a) with one consumer
// (Stages % 1 == 0). Rule 2: empty counts 128, every consumer thread arrives after its own
// last read of the slot (resident: after copying its words to registers; gather and phase-2
// B tiles: after wgmma.wait_group 0). Each slot has its own barrier and byte count (rule 3).
// hfull/hfree[k][2] worker k's phase-2 h double buffer, chunk sequence q. Producer warp k: one cp.async noinc
// arrival per lane after its h-row and raw-scale copies, 32 arrivals after the header (64);
// consumer worker k, 128 threads, every q in order: rule 1 (a). hfree counts 128, each
// thread after its chunk's last MMA retired and its last scale read (rule 2).
// xbar[WIN] resident x, one phase per launch (parity 0); not a ring.
// rbar routing tables built by warp 0, one phase per launch, 32 lane arrivals after __syncwarp.
// red[2][WGS] CTA tile reduction buffers, item parity. Written by each worker before the CTA named
// barrier of its item, read by the item's epilogue worker after it; buffer i % 2 is written
// again at item i + 2, after every worker passed the barrier of item i + 1, which the
// epilogue worker of item i reaches only after its reads.
// Global counters (workspace, zero between launches; not rings, no parity):
// tile_cnt[tile] split-tile arrivals (tile index over all virtual experts): each segment's epilogue
// worker stores its partial, then one acq_rel add; the arrival that sees S - 1 reads all
// partials (ordered by the acquire) and stores 0 back. No thread waits on it.
// ready[v] completed w13 tiles of virtual expert v, release adds after h is stored; phase-2 weight
// warps poll with acquire until TILES. Restored to 0 by the exit election.
// p2_next phase-2 chunk claims (relaxed add, value only indexes work).
// workers_done exit election among the weight-stream warps, one acq_rel add each after its last
// ready poll / claim; the last one (workers - 1) restores ready, p2_next and itself. Every
// reader of ready and p2_next in this launch has already added, so the restore races none.

#include "moe/fp4_experts/runtime.cuh"

namespace deepseek_v41::kernels::sm90a::moe::fp4_low_lat {

using namespace fp4;
using fp4_common::smem_u32;

inline constexpr int kMaxRows = kFp4ResidentMaxCapacity;
inline constexpr int kMaxSlots = kMaxRows * 6;
inline constexpr int kMaxVirt = kMaxSlots;  // one virtual expert per active expert (rows <= NT)
inline constexpr int kCtaBar = 8;           // named barrier of all consumer warpgroups of a CTA

// Runtime options (attribution switches for profiling).
enum : unsigned {
    kOptTab = 4,       // column tables built at routing time (otherwise the epilogue and gather read them per tile)
    kOptXRows = 16,    // resident x: copy only the live rows (columns >= rows hold stale data, never stored)
    kOptXsAsync = 32,  // gather: the rows' UE8M0 bytes copied by cp.async with the rows, read raw by the MMA
};

struct Params : fp4::Params {
    unsigned opt = kOptTab | kOptXRows | kOptXsAsync;
};

template <class C>
struct Shape {
    static constexpr int NT = C::NT;
    static constexpr int kMaxVirt = C::GATHER ? C::kMaxV : kMaxSlots;
    static constexpr int kTabVirt = C::GATHER ? 1 : kMaxSlots;
    static constexpr int kTabSlots = C::GATHER ? 1 : kMaxSlots;
    static constexpr int kRowOrder = C::GATHER ? 1 : kMaxRows;
    static constexpr int kHRaw = NT * kHsStride;  // raw UE8M0 rows of the chunk's h
    // h tile, float scales, raw scales, header (rounded to 128B for hbuf[cw][b] alignment)
    static constexpr int kHBuf = ((C::kHTile + C::G2 * NT * 4 + kHRaw + 16 + 127) / 128) * 128;
    static_assert(C::GATHER || C::NT == kMaxRows, "resident small-T form: one virtual expert per active expert");
};

template <class C>
struct Smem {
    alignas(1024) std::uint8_t ring[C::WGS][C::RING][C::kStageBytes];
    alignas(128) std::uint8_t x[C::kXBytes];
    alignas(128) std::uint8_t hbuf[C::WGS][2][Shape<C>::kHBuf];
    alignas(16) float red[2][C::WGS][128 * C::NA];
    alignas(16) std::uint8_t xs[C::kXsBytes];
    alignas(16) float xsf[C::WGS][C::kXsf];
    int2 vinfo[Shape<C>::kMaxVirt];              // {expert | (evict << 15) | (rows << 16), first sorted position}
    int vpos[Shape<C>::kTabVirt][C::NT];         // resident: sorted position of a column, -1 if none
    float vw[Shape<C>::kTabVirt][C::NT];         // resident: routing weight of that column
    int act[Shape<C>::kTabVirt];
    int sslot[Shape<C>::kTabSlots];
    float swt[Shape<C>::kTabSlots];
    float amax[C::WGS][4][C::NT];
    int bcast[4];
    int done_old[C::WGS];
    std::uint32_t row_order[Shape<C>::kRowOrder];
    std::uint64_t full[C::WGS][C::RING];
    std::uint64_t empty[C::WGS][C::RING];
    std::uint64_t hfull[C::WGS][2];
    std::uint64_t hfree[C::WGS][2];
    std::uint64_t red_full[2];
    std::uint64_t red_free[2];
    std::uint64_t xbar[C::WIN];
    std::uint64_t rbar;
};

// Phase-1 plan of one launch. Items of CTA c, in order: its tail segment (if any), then full rounds k = 0..q-1
// (tile k * grid + c). Tail: tiles q * grid + i (i < r), each cut into S K segments; CTA c < r * S holds
// segment c % S of tail tile c / S.
struct Plan {
    int tiles, q, r, S, win;
    __device__ __forceinline__ int items(int c) const { return q + (c < r * S ? 1 : 0); }
    __device__ __forceinline__ bool has_tail(int c) const { return c < r * S; }
    // Item i of CTA c: tile, window range, segment (-1 = whole tile).
    __device__ __forceinline__ void item(int c, int grid, int i, int& tile, int& w0, int& w1, int& seg) const {
        if (has_tail(c)) {
            if (i == 0) {
                tile = q * grid + c / S;
                seg = S > 1 ? c % S : -1;
                const int s = c % S;
                w0 = s * win / S;
                w1 = (s + 1) * win / S;
                return;
            }
            --i;
        }
        tile = i * grid + c;
        w0 = 0;
        w1 = win;
        seg = -1;
    }
};

template <class C>
__device__ __forceinline__ Plan make_plan(int A, int grid) {
    Plan pl;
    pl.tiles = A * C::TILES;
    pl.q = pl.tiles / grid;
    pl.r = pl.tiles % grid;
    pl.S = pl.r ? max(1, min(C::WIN, grid / pl.r)) : 1;
    pl.win = C::WIN;
    return pl;
}

// fp4::mma_block with the wgmma batch size as a parameter: a smaller batch keeps fewer fragments and partials
// live, so the wgmmas of a block stay pipelined when the consumer register budget is small (three workers).
template <class C, int G, int KB_, int Probe = 0, bool RawXs = false, int RawXsStride = C::W1, class Release>
__device__ __forceinline__ void mma_block_kb(const std::uint8_t* blk, const std::uint8_t* btile, int g_b0, int t,
                                          float (&acc)[C::NA], Release&& release, const float* xsf) {
    constexpr int NT = C::NT, NA = C::NA;
    constexpr int KB = KB_;  // groups per wgmma batch; two batches in flight
    constexpr int NBT = (G + KB - 1) / KB;
    constexpr int NP = G / 2, NM = (G + 3) / 4;
    uint4 wv[NP];
    uint2 wt = make_uint2(0, 0);
    uint2 mv[NM];
#pragma unroll
    for (int i = 0; i < NP; ++i) wv[i] = *reinterpret_cast<const uint4*>(blk + i * 2048 + t * 16);
    if constexpr (G % 2) wt = *reinterpret_cast<const uint2*>(blk + NP * 2048 + t * 8);
#pragma unroll
    for (int i = 0; i < NM; ++i) mv[i] = *reinterpret_cast<const uint2*>(blk + G * 1024 + w4::meta_index(0, 4 * i, G, t, 0));
    release();
    if constexpr (Probe & 8) {  // attribution: block loads only
        std::uint32_t x = 0;
#pragma unroll
        for (int i = 0; i < NP; ++i) x ^= wv[i].x ^ wv[i].y ^ wv[i].z ^ wv[i].w;
#pragma unroll
        for (int i = 0; i < NM; ++i) x ^= mv[i].x ^ mv[i].y;
        acc[0] += __uint_as_float(x & 0x3fffffu);
        return;
    }
    auto word = [&](int g, int h) -> std::uint32_t {
        if (g < 2 * NP) {
            const uint4 v = wv[g / 2];
            return (g & 1) ? (h ? v.w : v.z) : (h ? v.y : v.x);
        }
        return h ? wt.y : wt.x;
    };
    const wgm::SharedDescriptor d0 = bdesc<C>(btile, 0);
    const int quad = t % 4;
    float part[2][KB][NA];
#pragma unroll
    for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int j = 0; j < KB; ++j)
#pragma unroll
            for (int i = 0; i < NA; ++i) part[x][j][i] = 0.0f;
    std::uint32_t a[2][KB][4];
#pragma unroll
    for (int bt = 0; bt <= NBT; ++bt) {
        if (bt < NBT) {
            const int cb = bt & 1;
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                const int g = bt * KB + j;
                if (g < G) {
                    const uint2 dl = w4::decode_b1(word(g, 0));
                    const uint2 dh = w4::decode_b1(word(g, 1));
                    a[cb][j][0] = dl.x;
                    a[cb][j][1] = dh.x;
                    a[cb][j][2] = dl.y;
                    a[cb][j][3] = dh.y;
                }
            }
            fp4_common::wgmma_fence();
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                const int g = bt * KB + j;
                if (g < G) {
                    wgm::SharedDescriptor d = d0;
                    d.bits += static_cast<std::uint64_t>((g_b0 + g) * (NT * 32 / 16));
                    w4::MmaRs<NT>::e4m3(a[cb][j], d, part[cb][j], 0);
                }
            }
            fp4_common::wgmma_commit();
        }
        if (bt > 0) {
            if (bt < NBT)
                fp4_common::wgmma_wait<1>();
            else
                fp4_common::wgmma_wait<0>();
            const int pb = (bt - 1) & 1;
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                const int g = (bt - 1) * KB + j;
                if (g >= G) continue;
                fp4_common::fence_regs(part[pb][j]);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a[pb][j][r]);
                if constexpr (Probe & 4) {  // attribution: no promotion
#pragma unroll
                    for (int i = 0; i < NA; ++i) acc[i] += part[pb][j][i];
                    continue;
                }
                // E8M0 byte of row lo / hi moved to bits 24..31 and shifted into the FP32 exponent field.
                const std::uint32_t mw = (g & 3) < 2 ? mv[g / 4].x : mv[g / 4].y;
                const std::uint32_t b0 = 2 * (g & 1);
                const float ws[2] = {__uint_as_float(w4::prmt(mw, 0u, 0x0444u | (b0 << 12)) >> 1),
                                     __uint_as_float(w4::prmt(mw, 0u, 0x0444u | ((b0 + 1) << 12)) >> 1)};
                float xsv[NT / 4];
                if constexpr (RawXs) {
                    // UE8M0 bytes [column][RawXsStride], 2^(e - 121) decoded on the fly (zero float scale SMEM!).
                    const std::uint8_t* xr = reinterpret_cast<const std::uint8_t*>(xsf) + 2 * quad * RawXsStride + g_b0 + g;
#pragma unroll
                    for (int c = 0; c < NT / 8; ++c) {
                        xsv[2 * c] = __uint_as_float(static_cast<std::uint32_t>(xr[8 * c * RawXsStride] + 6) << 23);
                        xsv[2 * c + 1] = __uint_as_float(static_cast<std::uint32_t>(xr[(8 * c + 1) * RawXsStride] + 6) << 23);
                    }
                } else {
                    const float* xr = xsf + (g_b0 + g) * NT + 2 * quad;
#pragma unroll
                    for (int c = 0; c < NT / 8; ++c) {
                        const float2 v = *reinterpret_cast<const float2*>(xr + 8 * c);
                        xsv[2 * c] = v.x;
                        xsv[2 * c + 1] = v.y;
                    }
                }
                w4::promote_b1<NT>(acc, part[pb][j], ws, xsv);
            }
        }
    }
}

template <class C, int Probe = 0, int KB = (C::NT <= 8 ? 8 : 4), bool FusedCombine = false>
__global__ void __launch_bounds__(C::kThreads, 1) experts_fp4_low_lat_kernel(const __grid_constant__ Params p) {
    constexpr int NT = C::NT, NA = C::NA, RD = C::RING, TILES = C::TILES, WIN = C::WIN, G2 = C::G2, WGS = C::WGS;
    constexpr int kHBuf = Shape<C>::kHBuf;
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Smem<C>& sm = *reinterpret_cast<Smem<C>*>(smem_raw);
    const int tid = threadIdx.x;
    const int cta = blockIdx.x;
    const int grid = gridDim.x;
    const int workers = grid * WGS;
    DEEPSEEK_V41_TL_MARK(kExperts, kEntry);

    if (p.span && tid == 0) atomicMin(p.span, fp4_common::global_ns());
    auto mark = [&](int k) {
        if (p.trace) p.trace[(cta * WGS + (tid >= 128 ? tid / 128 - 1 : 0)) * kTrCount + k] = fp4_common::global_ns();
    };
    if (tid == 0) {
        mark(kTrStart);
        for (int k = 0; k < WGS; ++k) {
            for (int s = 0; s < RD; ++s) {
                fp4_common::mbar_init(&sm.full[k][s], C::kFullArrivals);
                fp4_common::mbar_init(&sm.empty[k][s], 128);
            }
            for (int b = 0; b < 2; ++b) {
                fp4_common::mbar_init(&sm.hfull[k][b], 64);
                fp4_common::mbar_init(&sm.hfree[k][b], 128);
            }
        }
        for (int rb = 0; rb < 2; ++rb) {
            fp4_common::mbar_init(&sm.red_full[rb], 128 * WGS);
            fp4_common::mbar_init(&sm.red_free[rb], 128);
        }
        for (int w = 0; w < WIN; ++w) fp4_common::mbar_init(&sm.xbar[w], 128 * WGS);
        fp4_common::mbar_init(&sm.rbar, 32);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    // Resident x (as fp4_moe): every window, one barrier per window, CTAs start at different windows.
    const int resident_rows = C::GATHER ? 0 : p.live_rows();
    auto load_x = [&]() {
        if (C::GATHER || tid < 128 || resident_rows == 0) return;
        constexpr int kChunks = C::W1 * 2;
        const int cols = (p.opt & kOptXRows) ? resident_rows : NT;
        for (int k = 0; k < WIN; ++k) {
            const int w = (cta + k) % WIN;
            for (int i = tid - 128; i < NT * kChunks + NT; i += 128 * WGS) {
                if ((i < NT * kChunks ? i / kChunks : i - NT * kChunks) >= cols) continue;
                if (i < NT * kChunks) {
                    const int col = i / kChunks, kb = (w * kChunks + i % kChunks) * 16;
                    cp_async16z(smem_u32(sm.x + b_off<NT>(col, kb)), p.x_fp8 + static_cast<std::size_t>(col < resident_rows ? col : 0) * kHidden + kb,
                                col < resident_rows);
                } else {
                    const int col = i - NT * kChunks;
                    cp_async16z(smem_u32(sm.xs + col * kHiddenGroups + w * C::W1),
                                p.x_scale + static_cast<std::size_t>(col < resident_rows ? col : 0) * kHiddenGroups + w * C::W1, col < resident_rows);
                }
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.xbar[w])) : "memory");
        }
    };
    if (p.x_before_wait) load_x();
    fp4_common::pdl_wait();
    DEEPSEEK_V41_TL_MARK(kExperts, kWaited);
    DEEPSEEK_V41_TL_MARK(kExperts, kTriggered);
    fp4_common::pdl_trigger();

    // Every CTA skips the counters for an empty step. Nonempty steps keep all workers in the exit election.
    const int rows = C::GATHER ? p.live_rows() : resident_rows;
    if (rows == 0) return;
    if (!p.x_before_wait) load_x();

    // Lean routing: load ONLY the na active experts (instead of scanning all 384!).
    // In gather mode, split experts with count > NT into virtual experts of <= NT rows in sm.vinfo.
    const bool tab = !C::GATHER && ((p.opt & kOptTab) != 0);
    if (tid < 32) {
        if constexpr (C::GATHER) {
            const int na = *p.num_active;
            int base = 0;
            for (int i0 = 0; i0 < na; i0 += 32) {
                const int i = i0 + tid;
                int e = 0, n = 0, off = 0, nv = 0;
                if (i < na) {
                    e = p.active_experts[i];
                    n = p.expert_count[e];
                    off = p.expert_offset[e];
                    nv = (n + NT - 1) / NT;
                }
                int incl = nv;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const int o = __shfl_up_sync(0xffffffffu, incl, d);
                    if (tid >= d) incl += o;
                }
                for (int c = 0; c < nv; ++c) {
                    const int r = min(NT, n - c * NT);
                    const int idx = base + incl - nv + c;
                    if (idx < Shape<C>::kMaxVirt) {
                        sm.vinfo[idx] = make_int2(e | ((nv == 1 ? 1 : 0) << 15) | (r << 16), off + c * NT);
                    }
                }
                base += __shfl_sync(0xffffffffu, incl, 31);
            }
            if (tid == 0) {
                sm.bcast[2] = min(base, Shape<C>::kMaxVirt);
                mark(kTrRouting);
            }
            __syncwarp();
            fp4_common::mbar_arrive(&sm.rbar);
        } else {
            const int nslots = rows * p.top_k;
            const int na = *p.num_active;
            int a_[2], s_[2];
            float w_[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = tid + 32 * k;
                a_[k] = i < nslots ? p.active_experts[i] : 0;
                s_[k] = tab && i < nslots ? p.sorted_slot[i] : 0;
                w_[k] = tab && i < nslots ? p.topk_weight[i] : 0.0f;
            }
            const int A = min(na, kMaxVirt);
            int cnt_[2], off_[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = tid + 32 * k;
                cnt_[k] = i < A ? p.expert_count[a_[k]] : 0;
                off_[k] = i < A ? p.expert_offset[a_[k]] : 0;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = tid + 32 * k;
                if (i < A) sm.act[i] = a_[k];
                if (i < kMaxSlots) {
                    sm.sslot[i] = s_[k];
                    sm.swt[i] = w_[k];
                }
            }
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int v = tid + 32 * k;
                if (v < A) {
                    const int e = a_[k], n = cnt_[k], off = off_[k];
                    sm.vinfo[v] = make_int2(e | (1 << 15) | (n << 16), off);
                    if (tab) {
#pragma unroll
                        for (int c = 0; c < NT; ++c) {
                            sm.vpos[v][c] = -1;
                            sm.vw[v][c] = 0.0f;
                        }
                        for (int r = 0; r < n; ++r) {
                            const int slot = sm.sslot[off + r];
                            const int col = slot / p.top_k;
                            sm.vpos[v][col] = off + r;
                            sm.vw[v][col] = sm.swt[slot];
                        }
                    }
                }
            }
            if constexpr (FusedCombine) {
                if (tid < rows) {
                    sm.row_order[tid] = fp4::fp4_row_order_word(
                        p.topk_idx + static_cast<std::size_t>(tid) * p.top_k, p.top_k);
                }
            }
            if (tid == 0) {
                sm.bcast[2] = A;
                mark(kTrRouting);
            }
            __syncwarp();
            fp4_common::mbar_arrive(&sm.rbar);
        }
    }
    if (tid >= 32) fp4_common::mbar_wait(&sm.rbar, 0);
    const int A = sm.bcast[2];
    auto vexp = [&](int v) { return sm.vinfo[v].x & 0x7fff; };
    auto vevict = [&](int v) { return !C::GATHER || ((sm.vinfo[v].x & 0x8000) != 0); };
    auto vrows = [&](int v) { return sm.vinfo[v].x >> 16; };
    auto vposf = [&](int v) { return sm.vinfo[v].y; };
    const Plan pl = make_plan<C>(A, grid);
    const int nitems = pl.items(cta);
    constexpr int kCkCap = (C::D <= 288 && !C::GATHER) ? 3 : kMaxChunk;
    constexpr int kCkDiv = (C::D <= 288) ? (C::GATHER ? 2 : 1) : (C::GATHER ? 4 : 2);
    const int ck = max(1, min(kCkCap, (A * kRowTiles) / (workers * kCkDiv)));
    const int cpe = (kRowTiles + ck - 1) / ck;
    const int last_end = (pl.q - 1) * grid + pl.r * pl.S;
    const int v0 = (pl.q > 0 && pl.r > 0 && A > 0) ? (((last_end + TILES - 1) / TILES) % A) : 0;
    auto cid_to_v = [&](int cid) { return (v0 + (cid / cpe)) % A; };
    // Rotate K-window ownership across items so each tile's epilogue worker takes the largest slice
    // (rk == WGS - 1, e.g. 4 of 10 windows) and arrives last at red_full with zero barrier stall.
    auto kwin_rk = [&](int k, int it) {
        const int ew = it % WGS;
        return (k + (WGS - 1) - ew + WGS) % WGS;
    };
    auto kwin = [&](int k, int it, int w0, int w1, int& a, int& b) {
        const int rk = kwin_rk(k, it);
        const int n = w1 - w0;
        a = w0 + rk * n / WGS;
        b = w0 + (rk + 1) * n / WGS;
    };

    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);
    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        const int warp = tid / 32, lane = tid & 31;
        if (warp < WGS) {
            auto w13_src = [&](int tile, int w) {
                return p.w13 + (static_cast<std::size_t>(vexp(tile / TILES)) * TILES * WIN + (tile % TILES) * WIN + w) * C::B13;
            };
            const std::uint64_t evict = fp4_common::policy_evict_first();
            int j = 0;
            int gv = -1, tok = 0, grows = 0;
            for (int i = 0; i < nitems; ++i) {
                int tile, w0, w1, sg, a, z;
                pl.item(cta, grid, i, tile, w0, w1, sg);
                kwin(warp, i, w0, w1, a, z);
                const int v = tile / TILES;
                const bool use_evict = vevict(v);
                if constexpr (C::GATHER) {
                    if (a < z && v != gv) {
                        gv = v;
                        grows = vrows(v);
                        tok = lane < grows ? p.sorted_slot[vposf(v) + lane] / p.top_k : 0;
                    }
                }
                for (int w = a; w < z; ++w, ++j) {
                    const int s = j % RD;
                    if (j >= RD) fp4_common::mbar_wait(&sm.empty[warp][s], ((j / RD) - 1) & 1);
                    if (lane == 0) {
                        fp4_common::mbar_arrive_tx(&sm.full[warp][s], C::B13);
                        if (use_evict)
                            fp4_common::bulk_g2s(sm.ring[warp][s], w13_src(tile, w), C::B13, &sm.full[warp][s], evict);
                        else
                            fp4_common::bulk_g2s_plain(sm.ring[warp][s], w13_src(tile, w), C::B13, &sm.full[warp][s]);
                    }
                    if constexpr (C::GATHER) {
                        std::uint8_t* gx = sm.ring[warp][s] + C::kB13r;
                        std::uint8_t* gxs = gx + C::kGx;
                        static_assert(C::W1 * 32 / 16 == 32, "one 16-byte chunk per lane");
                        for (int r = 0; r < grows; ++r) {
                            const int tr = __shfl_sync(0xffffffffu, tok, r);
                            cp_async16(smem_u32(gx + b_off<NT>(r, lane * 16)), p.x_fp8 + static_cast<std::size_t>(tr) * kHidden + w * C::W1 * 32 + lane * 16);
                        }
                        static_assert(C::W1 == 16, "one 16-byte scale chunk per gathered row and window");
                        if (lane < grows)
                            cp_async16(smem_u32(gxs + lane * C::W1),
                                       p.x_scale + static_cast<std::size_t>(tok) * kHiddenGroups + w * C::W1);
                        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.full[warp][s])) : "memory");
                        fp4_common::mbar_arrive(&sm.full[warp][s]);
                    }
                    __syncwarp();
                }
            }

            const int chunks = (p.probe & 2) ? 0 : A * cpe;
            auto issue_w2 = [&](int e, int rt, bool use_evict) {
                const int s = j % RD;
                if (j >= RD) fp4_common::mbar_wait(&sm.empty[warp][s], ((j / RD) - 1) & 1);
                if (lane == 0) {
                    fp4_common::mbar_arrive_tx(&sm.full[warp][s], C::B2);
                    const std::uint8_t* src = p.w2 + (static_cast<std::size_t>(e) * kRowTiles + rt) * C::B2;
                    if (use_evict)
                        fp4_common::bulk_g2s(sm.ring[warp][s], src, C::B2, &sm.full[warp][s], evict);
                    else
                        fp4_common::bulk_g2s_plain(sm.ring[warp][s], src, C::B2, &sm.full[warp][s]);
                }
                if constexpr (C::GATHER) {
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.full[warp][s])) : "memory");
                    fp4_common::mbar_arrive(&sm.full[warp][s]);
                }
                __syncwarp();
                ++j;
            };
            // Phase 2 (as fp4_moe): up to RING of the chunk's weight blocks, then its h, then the rest.
            for (int q = 0;; ++q) {
                int cid = 0;
                if (lane == 0) cid = atomicAdd(p.p2_next, 1);
                cid = __shfl_sync(0xffffffffu, cid, 0);
                const int b = q & 1;
                std::uint8_t* ht = sm.hbuf[warp][b];
                int* hdr = reinterpret_cast<int*>(ht + kHBuf - 16);
                if (cid >= chunks) {
                    if (q >= 2) fp4_common::mbar_wait(&sm.hfree[warp][b], ((q >> 1) - 1) & 1);
                    if (lane == 0) hdr[0] = -1;
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.hfull[warp][b])) : "memory");
                    __syncwarp();
                    fp4_common::mbar_arrive(&sm.hfull[warp][b]);
                    break;
                }
                const int vv = cid_to_v(cid), rt0 = (cid % cpe) * ck, nrt = min(ck, kRowTiles - rt0);
                const int e = vexp(vv);
                const bool use_evict = vevict(vv);
                const int pre = min(nrt, RD);
                for (int r = 0; r < pre; ++r) issue_w2(e, rt0 + r, use_evict);
                if (q >= 2) fp4_common::mbar_wait(&sm.hfree[warp][b], ((q >> 1) - 1) & 1);
                while (fp4_common::ld_acquire(p.ready + vv) < TILES) {
                }
                const int off = vposf(vv), n = vrows(vv);
                constexpr int kHChunks = C::D / 16;
                for (int i = lane; i < n * kHChunks; i += 32) {
                    const int rr = i / kHChunks, c = i % kHChunks;
                    cp_async16(smem_u32(ht + b_off<NT>(rr, c * 16)), p.h_fp8 + static_cast<std::size_t>(off + rr) * C::D + c * 16);
                }
                // Raw scale rows of the chunk (kHsStride bytes each), converted by the consumer.
                std::uint8_t* raw = ht + C::kHTile + G2 * NT * 4;
                for (int i = lane; i < n * (kHsStride / 16); i += 32) {
                    const int rr = i / (kHsStride / 16), c = i % (kHsStride / 16);
                    cp_async16(smem_u32(raw + rr * kHsStride + c * 16), p.h_scale + static_cast<std::size_t>(off + rr) * kHsStride + c * 16);
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.hfull[warp][b])) : "memory");
                if (lane == 0) hdr[0] = cid;
                __syncwarp();
                fp4_common::mbar_arrive(&sm.hfull[warp][b]);
                for (int r = pre; r < nrt; ++r) issue_w2(e, rt0 + r, use_evict);
            }
            // Counter restore, elected among the weight-stream warps after their last ready poll and chunk claim,
            // off the consumers' exit path. Every phase-1 release of ready[v] happened before some poll observed
            // ready[v] == TILES (each virtual expert has phase-2 items), so it precedes the restore.
            if (!(p.probe & 2)) {
                int old = 0;
                if (lane == 0) old = fp4_common::atom_add_acq_rel(p.workers_done, 1);
                old = __shfl_sync(0xffffffffu, old, 0);
                if (old == workers - 1) {
                    for (int a = lane; a < A; a += 32) p.ready[a] = 0;
                    if (lane == 0) {
                        *p.workers_done = 0;
                        *p.p2_next = 0;
                    }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(WGS == 2 ? 232 : 152) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t / 32, lane = t % 32, quad = lane % 4;
    const int bar = 1 + cw;
    float* xsf = sm.xsf[cw];
    std::uint32_t win_ready = 0;

    int j = 0;
    bool first_block = true;
    for (int it = 0; it < nitems; ++it) {
        int tile, w0, w1, seg, a, z;
        pl.item(cta, grid, it, tile, w0, w1, seg);
        kwin(cw, it, w0, w1, a, z);
        float acc[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i) acc[i] = 0.0f;
        for (int w = a; w < z; ++w, ++j) {
            if (!C::GATHER && !((win_ready >> w) & 1u)) {
                fp4_common::mbar_wait(&sm.xbar[w], 0);
                fp4_common::fence_proxy_async();  // x arrived by cp.async (generic proxy); the wgmma reads it as B (async proxy)
                for (int i = t; i < C::W1 * NT; i += 128) {
                    const int g = w * C::W1 + i / NT, col = i % NT;
                    xsf[g * NT + col] = col < rows ? __uint_as_float(static_cast<std::uint32_t>(sm.xs[col * kHiddenGroups + g] + 6) << 23) : 0.0f;
                }
                named_bar(bar, 128);
                win_ready |= 1u << w;
            }
            const int s = j % RD;
            fp4_common::mbar_wait(&sm.full[cw][s], (j / RD) & 1);
            if constexpr (C::GATHER) fp4_common::fence_proxy_async();  // gathered x rows: cp.async writes, wgmma B reads
            if (first_block && t == 0) mark(kTrFirstFull);
            first_block = false;
            auto release = [&]() {
                fp4_common::fence_proxy_async();  // generic reads of a slot the producer refills by bulk copy
                fp4_common::mbar_arrive(&sm.empty[cw][s]);
            };
            if (!(p.probe & 1)) {
                if constexpr (C::GATHER) {
                    const float* gxs = reinterpret_cast<const float*>(sm.ring[cw][s] + C::kB13r + C::kGx);
                    mma_block_kb<C, C::W1, KB, Probe, true, C::W1>(sm.ring[cw][s], sm.ring[cw][s] + C::kB13r, 0, t, acc, [] {}, gxs);
                    release();
                } else
                    mma_block_kb<C, C::W1, KB, Probe>(sm.ring[cw][s], sm.x, w * C::W1, t, acc, release, xsf);
            } else
                release();
        }
        if (t == 0 && it == nitems - 1) mark(kTrP1Last);

        // Non-blocking CTA reduction via 2-stage mbarrier ring: non-epilogue workers proceed to the next
        // tile immediately without waiting on the epilogue worker's extra K window or epilogue.
        const int rb = it & 1;
        const int ew = it % WGS;
        const int rk = kwin_rk(cw, it);
        if (it >= 2) fp4_common::mbar_wait(&sm.red_free[rb], ((it >> 1) - 1) & 1);
        {
            float* dst = sm.red[rb][rk] + t * NA;
#pragma unroll
            for (int i = 0; i < NA; i += 4) *reinterpret_cast<float4*>(dst + i) = make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
        }
        fp4_common::mbar_arrive(&sm.red_full[rb]);
        if (cw != ew) continue;
        fp4_common::mbar_wait(&sm.red_full[rb], (it >> 1) & 1);
#pragma unroll
        for (int i = 0; i < NA; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int k = 0; k < WGS; ++k) {
            const float* src = sm.red[rb][k] + t * NA;
#pragma unroll
            for (int i = 0; i < NA; i += 4) {
                const float4 v = *reinterpret_cast<const float4*>(src + i);
                acc[i] += v.x;
                acc[i + 1] += v.y;
                acc[i + 2] += v.z;
                acc[i + 3] += v.w;
            }
        }
        fp4_common::mbar_arrive(&sm.red_free[rb]);
        if (seg >= 0) {
            // Tail tile cut over S CTAs: publish this CTA's segment; the last arrival adds them in segment order.
            constexpr int stride = 128 * NA;
            const int first_cta = (tile - pl.q * grid) * pl.S;
            float* part = p.part + static_cast<std::size_t>(first_cta) * stride + t * NA;
            float* dst = part + seg * stride;
#pragma unroll
            for (int i = 0; i < NA; i += 4) *reinterpret_cast<float4*>(dst + i) = make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
            named_bar(bar, 128);
            // The acq_rel RMW chain publishes the other segments to the last arrival; the WG barrier passes the
            // acquired data and the arrival index to the other threads.
            if (t == 0) sm.done_old[cw] = fp4_common::atom_add_acq_rel(p.tile_cnt + tile, 1);
            named_bar(bar, 128);
            if (sm.done_old[cw] != pl.S - 1) continue;
            if (t == 0) p.tile_cnt[tile] = 0;
            float sum[NA];
#pragma unroll
            for (int i = 0; i < NA; ++i) sum[i] = 0.0f;
            for (int k = 0; k < pl.S; ++k) {
                if (k == seg) {
#pragma unroll
                    for (int i = 0; i < NA; ++i) sum[i] += acc[i];
                } else {
                    const float* src = part + k * stride;
#pragma unroll
                    for (int i = 0; i < NA; i += 4) {
                        const float4 v = __ldcg(reinterpret_cast<const float4*>(src + i));
                        sum[i] += v.x;
                        sum[i + 1] += v.y;
                        sum[i + 2] += v.z;
                        sum[i + 3] += v.w;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[i] = sum[i];
        }

        const int va = tile / TILES, tl = tile % TILES;
        int cpos[NT / 4];
        float cwt[NT / 4];
        {
            if constexpr (C::GATHER) {
                const int off = vposf(va), n = vrows(va);
#pragma unroll
                for (int jj = 0; jj < NT / 8; ++jj)
#pragma unroll
                    for (int qq = 0; qq < 2; ++qq) {
                        const int col = 8 * jj + 2 * quad + qq;
                        if (col < n) {
                            const int slot = p.sorted_slot[off + col];
                            cpos[2 * jj + qq] = off + col;
                            cwt[2 * jj + qq] = p.topk_weight[slot];
                        } else {
                            cpos[2 * jj + qq] = -1;
                            cwt[2 * jj + qq] = 0.0f;
                        }
                    }
            } else if (tab) {
#pragma unroll
                for (int jj = 0; jj < NT / 8; ++jj)
#pragma unroll
                    for (int qq = 0; qq < 2; ++qq) {
                        const int col = 8 * jj + 2 * quad + qq;
                        cpos[2 * jj + qq] = sm.vpos[va][col];
                        cwt[2 * jj + qq] = sm.vw[va][col];
                    }
            } else {
                const int off = vposf(va), n = vrows(va);
#pragma unroll
                for (int jj = 0; jj < NT / 8; ++jj)
#pragma unroll
                    for (int qq = 0; qq < 2; ++qq) {
                        cpos[2 * jj + qq] = -1;
                        cwt[2 * jj + qq] = 0.0f;
                    }
                for (int r = 0; r < n; ++r) {
                    const int slot = p.sorted_slot[off + r];
                    const int col = slot / p.top_k;
                    if (col % 8 / 2 == quad) {
                        const int k = 2 * (col / 8) + (col % 2);
                        cpos[k] = off + r;
                        cwt[k] = p.topk_weight[slot];
                    }
                }
            }
        }
        float hv[NA / 2];
#pragma unroll
        for (int jj = 0; jj < NT / 8; ++jj) {
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                float gv = fp4_common::bf16_round(acc[4 * jj + qq]);
                float uv = fp4_common::bf16_round(acc[4 * jj + 2 + qq]);
                uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                gv = fminf(gv, kSwigluLimit);
                const float sl = __fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv)));
                float v = __fmul_rn(sl, uv);
                v = __fmul_rn(cwt[2 * jj + qq], v);
                hv[2 * jj + qq] = fp4_common::bf16_round(v);
            }
        }
#pragma unroll
        for (int i = 0; i < NA / 2; ++i) {
            float m = fabsf(hv[i]);
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
            if (lane < 4) sm.amax[cw][warp][8 * (i / 2) + 2 * quad + (i % 2)] = m;
        }
        named_bar(bar, 128);
        const int ch = 8 * warp + lane / 4;
#pragma unroll
        for (int i = 0; i < NA / 2; ++i) {
            const int col = 8 * (i / 2) + 2 * quad + (i % 2);
            const int pos = cpos[i];
            if (pos < 0) continue;
            float am = fmaxf(fmaxf(sm.amax[cw][0][col], sm.amax[cw][1][col]), fmaxf(sm.amax[cw][2][col], sm.amax[cw][3][col]));
            am = fmaxf(am, 1e-4f);
            const std::uint32_t bits = __float_as_uint(am * (1.0f / 448.0f));
            const int ex = static_cast<int>((bits >> 23) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0 ? 1 : 0);
            float y = hv[i] * __int_as_float((127 - ex) << 23);
            y = fminf(fmaxf(y, -448.0f), 448.0f);
            p.h_fp8[static_cast<std::size_t>(pos) * C::D + tl * 32 + ch] = __nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
            if (warp == 0 && lane < 4) p.h_scale[static_cast<std::size_t>(pos) * kHsStride + tl] = static_cast<std::uint8_t>(ex + 127);
        }
        // amax is read above and written again by this worker's next epilogue only after the barrier below.
        named_bar(bar, 128);
        if (t == 0) red_release_add(p.ready + va, 1);
    }
    if (t == 0) mark(kTrP1Done);

    // Phase 2: chunks as the weight-stream warp announces them in the h buffer header.
    for (int q = 0;; ++q) {
        const int b = q & 1;
        fp4_common::mbar_wait(&sm.hfull[cw][b], (q >> 1) & 1);
        fp4_common::fence_proxy_async();  // h rows: cp.async writes, wgmma B reads
        const int* hdr = reinterpret_cast<const int*>(sm.hbuf[cw][b] + kHBuf - 16);
        const int cid = hdr[0];
        if (cid < 0) break;
        const int vv = cid_to_v(cid), rt0 = (cid % cpe) * ck, nrt = min(ck, kRowTiles - rt0);
        const int off = vposf(vv), n = vrows(vv);
        if (q == 0 && t == 0) mark(kTrP2First);
        float* hsf = reinterpret_cast<float*>(sm.hbuf[cw][b] + C::kHTile);
        const std::uint8_t* raw = sm.hbuf[cw][b] + C::kHTile + G2 * NT * 4;
        for (int i = t; i < G2 * NT; i += 128) {
            const int g = i / NT, col = i % NT;
            hsf[i] = col < n ? __uint_as_float(static_cast<std::uint32_t>(raw[col * kHsStride + g] + 6) << 23) : 0.0f;
        }
        named_bar(bar, 128);
        int oslot[NT / 4];
#pragma unroll
        for (int jj = 0; jj < NT / 8; ++jj)
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int col = 8 * jj + 2 * quad + qq;
                oslot[2 * jj + qq] = col < n ? (tab ? sm.sslot[off + col] : p.sorted_slot[off + col]) : -1;
            }
        for (int r = 0; r < nrt; ++r, ++j) {
            const int s = j % RD;
            const int rt = rt0 + r;
            fp4_common::mbar_wait(&sm.full[cw][s], (j / RD) & 1);
            if (q == 0 && r == 0 && t == 0) mark(kTrX);  // first phase-2 weight block in shared memory
            float o[NA];
#pragma unroll
            for (int i = 0; i < NA; ++i) o[i] = 0.0f;
            auto release = [&]() {
                fp4_common::fence_proxy_async();  // generic reads of a slot the producer refills by bulk copy
                fp4_common::mbar_arrive(&sm.empty[cw][s]);
            };
            if (!(p.probe & 1))
                mma_block_kb<C, G2, KB>(sm.ring[cw][s], sm.hbuf[cw][b], 0, t, o, release, hsf);
            else
                release();
#pragma unroll
            for (int jj = 0; jj < NT / 8; ++jj) {
#pragma unroll
                for (int qq = 0; qq < 2; ++qq) {
                    const int slot = oslot[2 * jj + qq];
                    if (slot < 0) continue;
                    if (p.combine_flags & 8) {
                        auto* out16 = reinterpret_cast<__nv_bfloat16*>(p.slots) +
                                      static_cast<std::size_t>(slot) * kHidden + rt * 64 + 16 * warp + lane / 4;
                        out16[0] = __float2bfloat16_rn(o[4 * jj + qq]);
                        out16[8] = __float2bfloat16_rn(o[4 * jj + 2 + qq]);
                    } else {
                        float* out = p.slots + static_cast<std::size_t>(slot) * kHidden + rt * 64 + 16 * warp + lane / 4;
                        out[0] = o[4 * jj + qq];
                        out[8] = o[4 * jj + 2 + qq];
                    }
                }
            }
        }
        fp4_common::mbar_arrive(&sm.hfree[cw][b]);
    }

    if constexpr (FusedCombine) {
        // CTA-hierarchical arrival (132 atomics instead of 396!) + partial-spin early exit:
        // only the first `comb_ctas` (4..27 for T=1..8) wait on `gen` and combine in parallel
        // (1 warp-task per warp), while the other 105..128 CTAs exit immediately!
        const int comb_ctas = min(grid, (rows * 40 + (WGS * 4) - 1) / (WGS * 4));
        const int gen = (cw == 0 && t == 0) ? fp4_common::ld_acquire(p.rt_done + 1) : 0;
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        named_bar(kCtaBar, 128 * WGS);
        if (cw == 0 && t == 0) {
            const int old = fp4_common::atom_add_acq_rel(p.rt_done, 1);
            if (old == grid - 1) {
                p.rt_done[0] = 0;
                fp4_common::st_release(p.rt_done + 1, gen + 1);
            } else if (cta < comb_ctas) {
                while (fp4_common::ld_acquire(p.rt_done + 1) == gen) {
                }
            }
        }
        if (cta < comb_ctas) {
            named_bar(kCtaBar, 128 * WGS);
            fp4::fp4_grid_fused_combine(p, rows, cta * WGS + cw, comb_ctas * WGS, t, C::GATHER ? nullptr : sm.row_order);
        }
    }

    if (p.probe & 2) {
        // Attribution without phase 2: no ready polls, so the consumers elect the restore after phase 1.
        named_bar(bar, 128);
        if (t == 0) sm.done_old[cw] = fp4_common::atom_add_acq_rel(p.workers_done, 1);
        named_bar(bar, 128);
    }
    if ((p.probe & 2) && sm.done_old[cw] == workers - 1) {
        for (int a = t; a < A; a += 128) p.ready[a] = 0;
        if (t == 0) {
            *p.workers_done = 0;
            *p.p2_next = 0;
        }
    }
    if (t == 0) mark(kTrEnd);
    if (p.span && t == 0) atomicMax(p.span + 1, fp4_common::global_ns());
    if (cta == 0 && tid == 128) DEEPSEEK_V41_TL_MARK_ONE(kExperts, kExit);
}

template <class C>
constexpr std::size_t smem_bytes() {
    return sizeof(Smem<C>);
}

// Wgmma batch of an instance: 4 with three workers (152 registers), 8 otherwise.
template <class C>
inline constexpr int kDefaultKB = C::WGS == 3 ? 4 : 8;

template <class C, int KB = kDefaultKB<C>>
int launch(const MoeLaunch& l, cudaStream_t stream, const Params* tune = nullptr) {
    if (l.parallel.mode != ParallelMode::expert_tp || l.parallel.tp != kIntermediate / C::D)
        return static_cast<int>(cudaErrorInvalidValue);
    const bool host_rows = l.in.row_count == nullptr;
    if constexpr (C::GATHER) {
        if (!fp4_supports_capacity<C>(l.in.capacity, l.kind))
            return static_cast<int>(cudaErrorInvalidValue);
    } else {
        if (host_rows && (l.in.rows > kMaxRows || !fp4_supports_capacity<C, true>(l.in.capacity, l.kind)))
            return static_cast<int>(cudaErrorInvalidValue);
    }
    const int top_k = l.kind == LayerKind::main ? 6 : 3;
    constexpr int smem = static_cast<int>(smem_bytes<C>());
    const bool fused_combine = (l.combined_out != nullptr);
    int sms;
    const cudaError_t status = fused_combine
                                   ? launch_sms<&experts_fp4_low_lat_kernel<C, 0, KB, true>, smem>(host_rows, sms)
                                   : launch_sms<&experts_fp4_low_lat_kernel<C, 0, KB, false>, smem>(host_rows, sms);
    if (status != cudaSuccess) return static_cast<int>(status);
    const Workspace w = workspace_layout<C>(l.in.capacity, top_k, sms);
    auto* ws = static_cast<std::uint8_t*>(l.workspace);
    const auto* pk = static_cast<const Packed*>(l.packed);
    Params p = tune ? *tune : Params{};
    p.x_fp8 = l.in.x_fp8;
    p.x_scale = l.in.x_scale;
    p.rows = l.in.rows;
    p.row_count = l.in.row_count;
    p.top_k = top_k;
    p.experts = l.kind == LayerKind::main ? 384 : 128;
    p.expert_count = l.routing.expert_count;
    p.expert_offset = l.routing.expert_offset;
    p.sorted_slot = l.routing.sorted_slot;
    p.active_experts = l.routing.active_experts;
    p.num_active = l.routing.num_active;
    p.topk_weight = l.routing.topk_weight;
    p.topk_idx = l.routing.topk_idx;
    p.w13 = pk->w13;
    p.w2 = pk->w2;
    p.slots = l.slots.rows;
    p.h_fp8 = ws + w.h;
    p.h_scale = ws + w.hscale;
    p.part = reinterpret_cast<float*>(ws + w.part);
    p.tile_cnt = reinterpret_cast<int*>(ws + w.tile_cnt);
    p.ready = reinterpret_cast<int*>(ws + w.ready);
    p.workers_done = reinterpret_cast<int*>(ws + w.done);
    p.p2_next = reinterpret_cast<int*>(ws + w.p2next);
    p.rt_done = reinterpret_cast<int*>(ws + w.rt_done);
    p.shared_out = l.shared_out;
    p.combined_out = l.combined_out;
    p.combine_flags = l.combine_flags;
    const int grid_sms = (l.reserve_sms > 0 && sms - l.reserve_sms >= 16) ? (sms - l.reserve_sms) : sms;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid_sms);
    cfg.blockDim = dim3(C::kThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = l.pdl ? 1 : 0;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (fused_combine) {
        return static_cast<int>(cudaLaunchKernelEx(&cfg, experts_fp4_low_lat_kernel<C, 0, KB, true>, p));
    }
    return static_cast<int>(cudaLaunchKernelEx(&cfg, experts_fp4_low_lat_kernel<C, 0, KB, false>, p));
}

template <class C>
MoeVariant make_variant(const char* name, LayerKind kind, int tp) {
    MoeVariant v{};
    v.name = name;
    v.stage = Stage::experts;
    v.kind = kind;
    v.mode = ParallelMode::expert_tp;
    v.tp = tp;
    fp4::label_b1<C>(v);
    v.pack = [](const CanonicalLayer& L, const ParallelConfig& par, void** packed, std::size_t* bytes, cudaStream_t) {
        return fp4::pack<C>(L, par, packed, bytes);
    };
    v.release = &fp4::release;
    declare_workspace<C>(v);
    v.prepare = &prepare_instance<&experts_fp4_low_lat_kernel<C, 0, kDefaultKB<C>>, static_cast<int>(smem_bytes<C>())>;
    v.device_rows = true;
    v.supports_capacity = fp4_capacity_hook<C, true>(kind);
    v.launch = [](const MoeLaunch& l, cudaStream_t stream) { return fp4_low_lat::launch<C>(l, stream); };
    return v;
}

}  // namespace deepseek_v41::kernels::sm90a::moe::fp4_low_lat
