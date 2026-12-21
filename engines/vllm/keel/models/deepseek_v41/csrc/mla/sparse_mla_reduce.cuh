#pragma once

// Split-KV reduction components for the swap-AB families (E1-E4).
//
// A CTA that owns a share of a row's keys ends its key loop with the
// unnormalized O of its heads in a shared-memory staging ([head][16 groups]
// rows of kGroupStride floats) and the running (m, l) per head. The pieces
// here take it from there:
//
// - tile placement: which SWA and long-range tiles a split owns (even per
// kind, or long tiles water-filled onto the SWA tiles so every split gets
// the same total);
// - one merge formula for every way partials meet: m = max_k m_k,
// a_k = 2^(m_k - m), l = sum_k l_k a_k and o = sum_k o_k a_k in split
// order with fmaf, so E1, E3, the E2 fan-in and the E4 prologue produce
// the same bits for the same splits;
// - sinks: the ctx epilogue (normalize, BF16, inverse RoPE, act_quant into
// the wo_a layout) or an unnormalized partial (chain hop, E4 hand-off);
// - the tails of each reduction kind, run by every thread of the CTA once
// its key loop is done.
//
// Thread layout of the merge: a thread owns C consecutive float4 chunks
// (4C dims) of one head; a 32-dim act_quant group spans 8 / C adjacent
// lanes, which share the amax through shuffles.

#include "sparse_mla_swap_rd.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

inline constexpr int kMaxSplits = 10;
inline constexpr int kStagingGroupStride = 36;  // floats per staged 32-dim group (padded)

// Compile-time split options of an instance.
struct SplitConfig {
    bool swa_last = false;    // SWA tiles on the last splits, long tiles evenly with the remainder first.
    int head_groups = 1;      // E0: the rank's heads divided over CTAs that each read every key.
    bool fused_tail = false;  // Single-split rows also take the all-thread epilogue.
    int resident = 0;         // 0: one CTA per (row, split); 1: E3 slot ring; 2: cluster row queue.
};

// Resident schedules.
//
// 1 (E3 slot ring): grid = P CTAs, P a multiple of the splits S and at most
// the resident CTA count. Item i = (row i / S, split i % S) runs on CTA
// i % P in round i / P, so a row never straddles rounds. Its partial goes
// to slot i % P and its arrival counter is (i / S) % (P / S): the
// workspace depends on P only. A slot is reused by the same CTA one round
// later, after the row's merger released it; mergers of round g never wait
// on round g + 1, so the grid cannot deadlock.
// 2 (cluster row queue): grid = C clusters of S CTAs (S = 1: plain CTAs).
// Cluster c starts on row c, then takes tickets C, C + 1, ... from a
// counter (fetched while the current row runs); the S CTAs of a cluster
// work on the same row and merge it with E1. The last cluster to finish
// resets the counter.

// ---------------------------------------------------------------------------
// Tile placement.
//
// SWA tiles are known before griddepcontrol.wait and are prefetched while the
// split waits for the long-range count and resolves the record addresses, so
// they cost a split little; the long-range tiles set its finishing time.
//
// even (plan_swa / plan_long): each kind divided evenly on its own.
// swa_last: long tiles divided evenly with the remainder on the first
// splits, SWA tiles divided evenly over the last min(S, swa) splits, which
// are the ones with the fewest long tiles. Only the row's own counts enter,
// so a row's split points do not depend on the batch.

__device__ __forceinline__ RowPlan plan_swa_last(const SparseMlaInputs& in, std::uint32_t row, std::uint32_t split,
                                                 std::uint32_t splits) {
    RowPlan p = plan_swa(in, row, 0, 1);
    const std::uint32_t swa_tiles = p.swa_end;
    const std::uint32_t owners = min_u32(splits, swa_tiles);
    const std::uint32_t first_owner = splits - owners;
    p.swa_begin = p.swa_end = 0;
    if (split >= first_owner) {
        const std::uint32_t k = split - first_owner;
        p.swa_begin = k * swa_tiles / owners;
        p.swa_end = (k + 1) * swa_tiles / owners;
    }
    return p;
}

template <bool SwaLast>
__device__ __forceinline__ RowPlan plan_swa_split(const SparseMlaInputs& in, std::uint32_t row, std::uint32_t split,
                                                  std::uint32_t splits) {
    if constexpr (SwaLast) return plan_swa_last(in, row, split, splits);
    else return plan_swa(in, row, split, splits);
}

// Long-range tiles [begin, end) of a split: even division (floor at the
// split's boundaries), or for swa_last the remainder on the first splits.
template <bool SwaLast>
__device__ __forceinline__ void split_long_tiles(std::uint32_t tiles, std::uint32_t split, std::uint32_t splits,
                                                 std::uint32_t& begin, std::uint32_t& end) {
    if constexpr (SwaLast) {
        const std::uint32_t q = tiles / splits;
        const std::uint32_t r = tiles % splits;
        begin = split * q + min_u32(split, r);
        end = begin + q + (split < r ? 1u : 0u);
    } else {
        begin = split * tiles / splits;
        end = (split + 1) * tiles / splits;
    }
}

// After griddepcontrol.wait (the count is written by the directly preceding
// grid): a plain load, then the split's long-range tiles. The producer reads
// the same count in resolve_long_table and places tiles the same way.
template <bool SwaLast>
__device__ __forceinline__ void plan_long_split(const SparseMlaInputs& in, std::uint32_t row, std::uint32_t split,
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
    const std::uint32_t tiles = (p.long_count + kTileKeys - 1) / kTileKeys;
    split_long_tiles<SwaLast>(tiles, split, splits, p.long_begin, p.long_end);
}

// ---------------------------------------------------------------------------
// Synchronization helpers.

// Cluster barriers in the non-aligned form: the split tails and the row
// queue run inside every role's own branch, so different warps reach the same
// barrier from different code (see named_barrier in sparse_mla_common.cuh).
__device__ __forceinline__ void cluster_arrive_release() {
    asm volatile("barrier.cluster.arrive.release;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait_acquire() {
    asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
}

__device__ __forceinline__ std::uint32_t ld_acquire_gpu(const std::uint32_t* p) {
    std::uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_gpu(std::uint32_t* p, std::uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed_gpu(std::uint32_t* p, std::uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// Spin until the flag is set; acquire orders the reads that follow.
__device__ __forceinline__ void wait_flag(const std::uint32_t* p) {
    while (ld_acquire_gpu(p) == 0) {
    }
}

// Bulk copy from this CTA's shared memory into another CTA of the cluster,
// completing on that CTA's mbarrier (cluster addresses from mapa).
__device__ __forceinline__ void bulk_copy_to_cluster(std::uint32_t remote_destination, const void* source,
                                                     std::uint32_t bytes, std::uint32_t remote_barrier) {
    asm volatile(
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(remote_destination), "r"(shared_address(source)), "r"(bytes), "r"(remote_barrier) : "memory");
}

__device__ __forceinline__ void bulk_commit_and_wait_all() {
    asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;" ::: "memory");
}

// ---------------------------------------------------------------------------
// Partial sources. Each returns split k's (m, l) of a head and a float4 of
// its unnormalized O at dims [d, d + 4).

__device__ __forceinline__ int staging_offset(int head, int dim) {
    return (head * 16 + dim / 32) * kStagingGroupStride + dim % 32;
}

// This CTA's own staging (one split).
template <int Heads>
struct LocalSource {
    const float* staging;
    const float* ml;  // m[Heads], l[Heads]
    __device__ float m(int, int h) const { return ml[h]; }
    __device__ float l(int, int h) const { return ml[Heads + h]; }
    __device__ float4 o(int, int h, int d) const {
        return *reinterpret_cast<const float4*>(staging + staging_offset(h, d));
    }
};

// Remote shared-memory loads for the batched E1 merge: volatile so they stay
// after the cluster barrier, without a memory clobber so the merge arithmetic
// can be scheduled around them.
__device__ __forceinline__ std::uint32_t map_rank(std::uint32_t local, int rank) {
    std::uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank));
    return r;
}
__device__ __forceinline__ float ld_cluster_f32_free(std::uint32_t address) {
    float v;
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(address));
    return v;
}
__device__ __forceinline__ float4 ld_cluster_f4_free(std::uint32_t address) {
    float4 v;
    asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"(address));
    return v;
}

// Split k is cluster CTA k; its staging is read over distributed shared memory.
// share_stats: with one chunk per lane, the 8 lanes of a group fetch (m, l)
// of splits q and q + 8 only and pass them around by shuffles.
template <int Heads>
struct ClusterSource {
    static constexpr bool share_stats = true;
    const float* staging;
    const float* ml;
    __device__ float m(int k, int h) const { return ld_cluster_f32(remote_address(ml + h, k)); }
    __device__ float l(int k, int h) const { return ld_cluster_f32(remote_address(ml + Heads + h, k)); }
    __device__ float4 o(int k, int h, int d) const {
        return ld_cluster_f4(remote_address(staging + staging_offset(h, d), k));
    }
};

// Shared-memory receive buffer of the push variant: slices of every rank's
// staging for this CTA's groups, [rank][group - first][kStagingGroupStride].
template <int Heads>
struct ReceivedSource {
    const float* slices;  // rank r at slices + r * slice_floats
    const float* ml;      // [rank][2 * Heads]
    int slice_floats;
    int first_group;
    __device__ float m(int k, int h) const { return ml[k * 2 * Heads + h]; }
    __device__ float l(int k, int h) const { return ml[k * 2 * Heads + Heads + h]; }
    __device__ float4 o(int k, int h, int d) const {
        const int group = h * 16 + d / 32 - first_group;
        return *reinterpret_cast<const float4*>(slices + k * slice_floats + group * kStagingGroupStride + d % 32);
    }
};

// Partials in global memory, written by other CTAs of the grid; split
// `local`, when in range, is this CTA's own staging instead.
template <int Heads, int Rows = 1>
struct GlobalSource {
    const Partial<Heads>* all;
    int local;
    LocalSource<Heads * Rows> own;
    std::uint32_t row_stride = 0;  // Partial slots between consecutive rows of the request.

    __device__ int storage_head(int h) const {
        if constexpr (Rows == 1) return h;
        else return h % Heads;
    }
    __device__ const Partial<Heads>& partial(int k, int h) const {
        if constexpr (Rows == 1) return all[k];
        else return all[k + (h / Heads) * row_stride];
    }
    __device__ float m(int k, int h) const { return k == local ? own.m(0, h) : __ldcg(&partial(k, h).m[storage_head(h)]); }
    __device__ float l(int k, int h) const { return k == local ? own.l(0, h) : __ldcg(&partial(k, h).l[storage_head(h)]); }
    __device__ float4 o(int k, int h, int d) const {
        return k == local ? own.o(0, h, d) : __ldcg(reinterpret_cast<const float4*>(&partial(k, h).o[storage_head(h)][d]));
    }
};

// E2 hop: index 0 is the predecessor's running partial, index 1 this split.
template <int Heads>
struct ChainSource {
    const Partial<Heads>* previous;
    LocalSource<Heads> own;
    __device__ float m(int k, int h) const { return k == 0 ? __ldcg(&previous->m[h]) : own.m(0, h); }
    __device__ float l(int k, int h) const { return k == 0 ? __ldcg(&previous->l[h]) : own.l(0, h); }
    __device__ float4 o(int k, int h, int d) const {
        return k == 0 ? __ldcg(reinterpret_cast<const float4*>(&previous->o[h][d])) : own.o(0, h, d);
    }
};

// E4 hand-off read back by the consumer (SparseMlaOutputs::partial_o/_ml);
// heads are the rank's ctx heads.
template <int CtxHeads>
struct DeferredSource {
    const float* values;
    const float2* stats;
    std::uint32_t rows;  // partial_rows
    std::uint32_t row;
    __device__ std::size_t base(int k) const { return static_cast<std::size_t>(k) * rows + row; }
    __device__ float m(int k, int h) const { return __ldcg(&stats[base(k) * CtxHeads + h].x); }
    __device__ float l(int k, int h) const { return __ldcg(&stats[base(k) * CtxHeads + h].y); }
    __device__ float4 o(int k, int h, int d) const {
        return __ldcg(reinterpret_cast<const float4*>(values + (base(k) * CtxHeads + h) * kDim + d));
    }
};

// ---------------------------------------------------------------------------
// The merge formula. splits = 0 gives m = -inf, l = 0, o = 0 (idle lanes).

template <int C, int MaxSplits, class Source>
__device__ __forceinline__ void merge_chunks(const Source& src, int splits, int head, int dim0, float4 (&acc)[C],
                                             float& m_out, float& l_out) {
    constexpr int kBatch = C >= 8 ? 2 : (C == 4 ? 4 : (C == 2 ? 5 : MaxSplits));  // splits loaded per batch
    float m[MaxSplits];
    float l[MaxSplits];
    float4 v[kBatch][C];
    constexpr bool kShare = C == 1 && MaxSplits <= 16 && requires { Source::share_stats; };
    float m_lane[2], l_lane[2];
    if constexpr (kShare) {
        const int q = static_cast<int>(threadIdx.x) & 7;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = q + 8 * i;
            m_lane[i] = k < splits ? src.m(k, head) : -INFINITY;
            l_lane[i] = k < splits ? src.l(k, head) : 0.0f;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < MaxSplits; ++k) {
            if (k < splits) {
                m[k] = src.m(k, head);
                l[k] = src.l(k, head);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < kBatch && k < MaxSplits; ++k) {
        if (k < splits) {
            #pragma unroll
            for (int c = 0; c < C; ++c) v[k][c] = src.o(k, head, dim0 + 4 * c);
        }
    }
    if constexpr (kShare) {
        const int base = static_cast<int>(threadIdx.x) & 31 & ~7;
        #pragma unroll
        for (int k = 0; k < MaxSplits; ++k) {
            m[k] = __shfl_sync(0xffffffffu, m_lane[k / 8], base + k % 8);
            l[k] = __shfl_sync(0xffffffffu, l_lane[k / 8], base + k % 8);
        }
    }
    float mm = -INFINITY;
    #pragma unroll
    for (int k = 0; k < MaxSplits; ++k) {
        if (k < splits) mm = fmaxf(mm, m[k]);
    }
    const float mu = mm == -INFINITY ? 0.0f : mm;
    float a[MaxSplits];
    float lsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < MaxSplits; ++k) {
        if (k < splits) {
            a[k] = exp2f(m[k] - mu);
            lsum = fmaf(l[k], a[k], lsum);
        }
    }
    #pragma unroll
    for (int c = 0; c < C; ++c) acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int k0 = 0; k0 < MaxSplits; k0 += kBatch) {
        if (k0 > 0) {
            #pragma unroll
            for (int kk = 0; kk < kBatch; ++kk) {
                if (k0 + kk < MaxSplits && k0 + kk < splits) {
                    #pragma unroll
                    for (int c = 0; c < C; ++c) v[kk][c] = src.o(k0 + kk, head, dim0 + 4 * c);
                }
            }
        }
        #pragma unroll
        for (int kk = 0; kk < kBatch; ++kk) {
            const int k = k0 + kk;
            if (k < MaxSplits && k < splits) {
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    acc[c].x = fmaf(v[kk][c].x, a[k], acc[c].x);
                    acc[c].y = fmaf(v[kk][c].y, a[k], acc[c].y);
                    acc[c].z = fmaf(v[kk][c].z, a[k], acc[c].z);
                    acc[c].w = fmaf(v[kk][c].w, a[k], acc[c].w);
                }
            }
        }
    }
    m_out = mm;
    l_out = lsum;
}

// ---------------------------------------------------------------------------
// Sinks.

// Normalize, BF16, inverse RoPE on the last 64 dims (dim0 is the chunk's
// dim inside its head), act_quant of the 32-dim group shared by 8 / C lanes:
// E4M3 codes (4 per word, low byte first) and the biased UE8M0 exponent.
// Every lane of the warp calls it.
template <int C, bool Normalized = false>
__device__ __forceinline__ int quantize_chunks(const float4 (&acc)[C], float mm, float lsum, float sink2,
                                               const float* rope, int dim0, unsigned (&codes)[C]) {
    constexpr int V = 4 * C;
    constexpr int kLanes = C >= 8 ? 1 : 8 / C;
    const float inv = (mm == -INFINITY) ? 0.0f : __frcp_rn(lsum + exp2f(sink2 - mm));
    float v[V];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        v[4 * c] = Normalized ? acc[c].x : __bfloat162float(__float2bfloat16_rn(acc[c].x * inv));
        v[4 * c + 1] = Normalized ? acc[c].y : __bfloat162float(__float2bfloat16_rn(acc[c].y * inv));
        v[4 * c + 2] = Normalized ? acc[c].z : __bfloat162float(__float2bfloat16_rn(acc[c].z * inv));
        v[4 * c + 3] = Normalized ? acc[c].w : __bfloat162float(__float2bfloat16_rn(acc[c].w * inv));
    }
    if (dim0 >= kRopeBegin) {
        #pragma unroll
        for (int p = 0; p < V / 2; ++p) {
            const int pair = (dim0 - kRopeBegin) / 2 + p;
            const float c = rope[pair];
            const float sn = rope[kRopePairs + pair];
            const float x = v[2 * p];
            const float y = v[2 * p + 1];
            v[2 * p] = __bfloat162float(__float2bfloat16_rn(fmaf(y, sn, x * c)));
            v[2 * p + 1] = __bfloat162float(__float2bfloat16_rn(fmaf(-x, sn, y * c)));
        }
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < V; ++i) amax = fmaxf(amax, fabsf(v[i]));
    #pragma unroll
    for (int o = 1; o < kLanes; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const int exponent = ue8m0_exponent(amax);
    const float inverse = __uint_as_float(static_cast<unsigned>(254 - exponent) << 23);
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        codes[c] = fp8x4(v[4 * c] * inverse, v[4 * c + 1] * inverse, v[4 * c + 2] * inverse, v[4 * c + 3] * inverse);
    }
    return exponent;
}

// quantize_chunks, then the codes and the scale byte into the wo_a ctx layout
// (and the BF16 copy when bound); `active` masks the stores. When
// `out.bf16_raw` is set, writes BF16 directly after inverse RoPE with no FP8
// quantization/dequantization round-trip.
template <int CtxHeads, int C, bool Normalized = false>
__device__ __forceinline__ void store_ctx_chunks(const SparseMlaOutputs& out, std::uint32_t row, int ctx_head,
                                                 int dim0, const float4 (&acc)[C], float mm, float lsum, float sink2,
                                                 const float* rope, bool active) {
    if (out.bf16_raw) {
        constexpr int V = 4 * C;
        if (!out.fp8_blk128) {
            if (!active) return;
            const float inv = Normalized ? 1.0f : ((mm == -INFINITY) ? 0.0f : __frcp_rn(lsum + exp2f(sink2 - mm)));
            float v[V];
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                v[4 * c] = Normalized ? acc[c].x : __bfloat162float(__float2bfloat16_rn(acc[c].x * inv));
                v[4 * c + 1] = Normalized ? acc[c].y : __bfloat162float(__float2bfloat16_rn(acc[c].y * inv));
                v[4 * c + 2] = Normalized ? acc[c].z : __bfloat162float(__float2bfloat16_rn(acc[c].z * inv));
                v[4 * c + 3] = Normalized ? acc[c].w : __bfloat162float(__float2bfloat16_rn(acc[c].w * inv));
            }
            if (dim0 >= kRopeBegin) {
                #pragma unroll
                for (int p = 0; p < V / 2; ++p) {
                    const int pair = (dim0 - kRopeBegin) / 2 + p;
                    const float cs = rope[pair];
                    const float sn = rope[kRopePairs + pair];
                    const float x = v[2 * p];
                    const float y = v[2 * p + 1];
                    v[2 * p] = __bfloat162float(__float2bfloat16_rn(fmaf(y, sn, x * cs)));
                    v[2 * p + 1] = __bfloat162float(__float2bfloat16_rn(fmaf(-x, sn, y * cs)));
                }
            }
            unsigned b[2 * C];
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                b[2 * c] = pack_bf162(v[4 * c], v[4 * c + 1]);
                b[2 * c + 1] = pack_bf162(v[4 * c + 2], v[4 * c + 3]);
            }
            const std::uint32_t k0 = static_cast<std::uint32_t>(ctx_head * kDim + dim0);
            auto* bdst = out.ctx_bf16.row(row) + k0;
            if constexpr (C >= 2) {
                #pragma unroll
                for (int i = 0; i < C / 2; ++i) {
                    reinterpret_cast<uint4*>(bdst)[i] = make_uint4(b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]);
                }
            } else {
                *reinterpret_cast<uint2*>(bdst) = make_uint2(b[0], b[1]);
            }
            return;
        }
        float v[V];
        float amax = 0.0f;
        if (active) {
            const float inv = Normalized ? 1.0f : ((mm == -INFINITY) ? 0.0f : __frcp_rn(lsum + exp2f(sink2 - mm)));
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                v[4 * c] = Normalized ? acc[c].x : __bfloat162float(__float2bfloat16_rn(acc[c].x * inv));
                v[4 * c + 1] = Normalized ? acc[c].y : __bfloat162float(__float2bfloat16_rn(acc[c].y * inv));
                v[4 * c + 2] = Normalized ? acc[c].z : __bfloat162float(__float2bfloat16_rn(acc[c].z * inv));
                v[4 * c + 3] = Normalized ? acc[c].w : __bfloat162float(__float2bfloat16_rn(acc[c].w * inv));
            }
            if (dim0 >= kRopeBegin) {
                #pragma unroll
                for (int p = 0; p < V / 2; ++p) {
                    const int pair = (dim0 - kRopeBegin) / 2 + p;
                    const float cs = rope[pair];
                    const float sn = rope[kRopePairs + pair];
                    const float x = v[2 * p];
                    const float y = v[2 * p + 1];
                    v[2 * p] = __bfloat162float(__float2bfloat16_rn(fmaf(y, sn, x * cs)));
                    v[2 * p + 1] = __bfloat162float(__float2bfloat16_rn(fmaf(-x, sn, y * cs)));
                }
            }
            #pragma unroll
            for (int i = 0; i < V; ++i) amax = fmaxf(amax, fabsf(v[i]));
        }
        constexpr int kLanes128 = 32 / C;
        constexpr unsigned kGroupMask = (kLanes128 == 32) ? 0xffffffffu : ((1u << kLanes128) - 1u);
        const unsigned sub_mask = kGroupMask << ((threadIdx.x & 31) & ~(kLanes128 - 1));
        #pragma unroll
        for (int o = 1; o < kLanes128; o <<= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, o));
        }
        if (!active) return;
        const std::uint32_t k0 = static_cast<std::uint32_t>(ctx_head * kDim + dim0);
        if (out.ctx_bf16.data != nullptr) {
            unsigned b[2 * C];
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                b[2 * c] = pack_bf162(v[4 * c], v[4 * c + 1]);
                b[2 * c + 1] = pack_bf162(v[4 * c + 2], v[4 * c + 3]);
            }
            auto* bdst = out.ctx_bf16.row(row) + k0;
            if constexpr (C >= 2) {
                #pragma unroll
                for (int i = 0; i < C / 2; ++i) {
                    reinterpret_cast<uint4*>(bdst)[i] = make_uint4(b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]);
                }
            } else {
                *reinterpret_cast<uint2*>(bdst) = make_uint2(b[0], b[1]);
            }
        }
        if (out.ctx != nullptr) {
            constexpr std::size_t width = static_cast<std::size_t>(CtxHeads) * kDim;
            const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
            const float inv_s = __fdividef(1.0f, scale);
            unsigned codes[C];
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                codes[c] = fp8x4(v[4 * c] * inv_s, v[4 * c + 1] * inv_s,
                                 v[4 * c + 2] * inv_s, v[4 * c + 3] * inv_s);
            }
            std::uint8_t* dst = out.ctx + static_cast<std::size_t>(row) * width + k0;
            if constexpr (C >= 4) {
                #pragma unroll
                for (int i = 0; i < C / 4; ++i) {
                    reinterpret_cast<uint4*>(dst)[i] =
                        make_uint4(codes[4 * i], codes[4 * i + 1], codes[4 * i + 2], codes[4 * i + 3]);
                }
            } else if constexpr (C == 2) {
                *reinterpret_cast<uint2*>(dst) = make_uint2(codes[0], codes[1]);
            } else {
                *reinterpret_cast<unsigned*>(dst) = codes[0];
            }
            if ((k0 & 127u) == 0u) {
                reinterpret_cast<std::uint32_t*>(out.ctx_scales)[
                    static_cast<std::size_t>(k0 >> 7) * out.scale_rows + row] = __float_as_uint(scale);
            }
        }
        return;
    }
    unsigned codes[C];
    const int exponent = quantize_chunks<C, Normalized>(acc, mm, lsum, sink2, rope, dim0, codes);
    if (!active) return;
    constexpr std::size_t width = static_cast<std::size_t>(CtxHeads) * kDim;
    const std::uint32_t k0 = static_cast<std::uint32_t>(ctx_head * kDim + dim0);
    if (out.ctx != nullptr) {
        std::uint8_t* dst = out.ctx + row * width + k0;
        if constexpr (C >= 4) {
            #pragma unroll
            for (int i = 0; i < C / 4; ++i) {
                reinterpret_cast<uint4*>(dst)[i] = make_uint4(codes[4 * i], codes[4 * i + 1], codes[4 * i + 2], codes[4 * i + 3]);
            }
        } else if constexpr (C == 2) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(codes[0], codes[1]);
        } else {
            *reinterpret_cast<unsigned*>(dst) = codes[0];
        }
        if (k0 % 32 == 0) {
            out.ctx_scales[((k0 / 128) * out.scale_rows + row) * 4 + (k0 / 32) % 4] = static_cast<std::uint8_t>(exponent);
        }
    }
    if (out.ctx_bf16.data != nullptr) {
        const float scale = __uint_as_float(static_cast<unsigned>(exponent) << 23);
        unsigned b[2 * C];
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const unsigned lo = cvt_e4m3x2_f16x2(codes[c] & 0xffffu);
            const unsigned hi = cvt_e4m3x2_f16x2(codes[c] >> 16);
            const __half2 hl = *reinterpret_cast<const __half2*>(&lo);
            const __half2 hh = *reinterpret_cast<const __half2*>(&hi);
            b[2 * c] = pack_bf162(__low2float(hl) * scale, __high2float(hl) * scale);
            b[2 * c + 1] = pack_bf162(__low2float(hh) * scale, __high2float(hh) * scale);
        }
        auto* bdst = out.ctx_bf16.row(row) + k0;
        if constexpr (C >= 2) {
            #pragma unroll
            for (int i = 0; i < C / 2; ++i) {
                reinterpret_cast<uint4*>(bdst)[i] = make_uint4(b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]);
            }
        } else {
            *reinterpret_cast<uint2*>(bdst) = make_uint2(b[0], b[1]);
        }
    }
}

// Unnormalized partial (o, m, l) of a head's chunks; the lane holding dim 0
// writes m and l.
template <int Heads, int C>
__device__ __forceinline__ void store_partial_chunks(Partial<Heads>& dst, int head, int dim0, const float4 (&acc)[C],
                                                     float mm, float lsum) {
    float4* o = reinterpret_cast<float4*>(&dst.o[head][dim0]);
    #pragma unroll
    for (int c = 0; c < C; ++c) __stcg(o + c, acc[c]);
    if (dim0 == 0) {
        __stcg(&dst.m[head], mm);
        __stcg(&dst.l[head], lsum);
    }
}


// ---------------------------------------------------------------------------
// Tails: what every thread of a CTA does once its key loop is over and the
// staging holds its split's O and (m, l).
//
// Workspace (E2, E3): flags or counters, uint32 [rows * head_groups * splits]
// (256-byte aligned), then Partial<Heads> [rows * head_groups * splits].
// Every flag and counter returns to zero before the kernel ends.

template <int Heads, int HeadGroups, int Threads, int TailBarrier, int Rows = 1>
struct SplitTail {
    static constexpr int N = Heads * Rows;
    static constexpr int kCtxHeads = Heads * HeadGroups;
    static constexpr int kRowChunks = N * kDim / 4;
    // Chunks per thread and passes when one CTA covers the row (one pass with
    // 512 threads; the 128-thread tail of the C2 family takes several).
    static constexpr int kC = Rows > 1 ? 2 : (kRowChunks / Threads >= 4 ? 4 : kRowChunks / Threads);
    static constexpr int kPasses = kRowChunks / (Threads * kC);
    static_assert(kRowChunks % (Threads * kC) == 0 && (kC == 1 || kC == 2 || kC == 4));
    static constexpr int kGroups = Heads * 16;

    struct State {
        const KernelArguments& args;
        std::uint32_t row;
        std::uint32_t split;
        std::uint32_t splits;
        const float* staging;
        const float* ml;
        const float* rope;
        const float* sink2;
        std::uint32_t* flag;  // one shared word
        float* spare;         // shared region free after the key loop (push receive buffer)
        std::uint32_t valid_rows = Rows;
    };

    __device__ static std::uint32_t head_group() { return HeadGroups > 1 ? blockIdx.z : 0u; }

    __host__ __device__ static std::size_t flag_bytes(std::uint32_t rows, std::uint32_t splits) {
        return (static_cast<std::size_t>(rows) * HeadGroups * splits * sizeof(std::uint32_t) + 255) / 256 * 256;
    }
    static std::size_t workspace_bytes(std::uint32_t rows, std::uint32_t splits) {
        return flag_bytes(rows, splits) + static_cast<std::size_t>(rows) * HeadGroups * splits * sizeof(Partial<Heads>);
    }
    __device__ static std::uint32_t* flags(const State& s) { return reinterpret_cast<std::uint32_t*>(s.args.workspace); }
    __device__ static Partial<Heads>* partials(const State& s) {
        return reinterpret_cast<Partial<Heads>*>(s.args.workspace + flag_bytes(s.args.cap, s.splits));
    }
    __device__ static std::uint32_t slot(const State& s, std::uint32_t k) {
        return (s.row * HeadGroups + head_group()) * s.splits + k;
    }
    __device__ static void barrier() { named_barrier(TailBarrier, Threads); }

    // Thread's chunks when the CTA covers the whole row: chunks [tid C, tid C + C).
    __device__ static int row_chunk(int pass) { return (pass * Threads + static_cast<int>(threadIdx.x)) * kC; }
    __device__ static int row_head(int pass) { return row_chunk(pass) / (kDim / 4); }
    __device__ static int row_dim(int pass) { return (row_chunk(pass) % (kDim / 4)) * 4; }

    template <int C, int MaxSplits, class Source>
    __device__ static void merge_to_ctx(const State& s, const Source& src, int splits, int head, int dim0, bool active) {
        float4 acc[C];
        float mm, lsum;
        const bool valid = active && (Rows == 1 || head / Heads < s.valid_rows);
        merge_chunks<C, MaxSplits>(src, valid ? splits : 0, head, dim0, acc, mm, lsum);
        TAIL_CYC(4);
        if constexpr (Rows == 1) {
            store_ctx_chunks<kCtxHeads, C>(s.args.out, s.row, static_cast<int>(head_group()) * Heads + head, dim0,
                                           acc, mm, lsum, s.sink2[head], s.rope, valid);
        } else {
            const int row = head / Heads;
            store_ctx_chunks<kCtxHeads, C>(s.args.out, s.row + row, static_cast<int>(head_group()) * Heads + head % Heads,
                                           dim0, acc, mm, lsum, s.sink2[head], s.rope + row * kSparseMlaRopeDim, valid);
        }
        TAIL_CYC(5);
    }

    __device__ static void write_own_partial(const State& s, Partial<Heads>& dst) {
        const LocalSource<N> own{s.staging, s.ml};
        #pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            float4 acc[kC];
            const int head = row_head(pass);
            const int dim0 = row_dim(pass);
            #pragma unroll
            for (int c = 0; c < kC; ++c) acc[c] = own.o(0, head, dim0 + 4 * c);
            if constexpr (Rows == 1) {
                store_partial_chunks<Heads, kC>(dst, head, dim0, acc, own.m(0, head), own.l(0, head));
            } else if (head / Heads < s.valid_rows) {
                auto& row = (&dst)[(head / Heads) * HeadGroups * s.splits];
                store_partial_chunks<Heads, kC>(row, head % Heads, dim0, acc, own.m(0, head), own.l(0, head));
            }
        }
    }

    // Single split: normalize and quantize the staging.
    __device__ static void local(const State& s) {
        for (int pass = 0; pass < kPasses; ++pass) {
            merge_to_ctx<kC, 1>(s, LocalSource<N>{s.staging, s.ml}, 1, row_head(pass), row_dim(pass), true);
        }
    }

    // E3: write the partial, count arrivals; the last CTA merges in split order.
    __device__ static void last_cta(const State& s) {
        write_own_partial(s, partials(s)[slot(s, s.split)]);
        __threadfence();
        barrier();
        if (threadIdx.x == 0) {
            std::uint32_t* counter = flags(s) + slot(s, 0);
            const std::uint32_t arrived = atomicAdd(counter, 1u);
            const bool last = arrived == s.splits - 1;
            if (last) *counter = 0;
            *s.flag = last ? 1u : 0u;
        }
        barrier();
        if (*s.flag == 0) return;
        __threadfence();
        const GlobalSource<Heads, Rows> src{partials(s) + slot(s, 0), static_cast<int>(s.split),
                                           {s.staging, s.ml}, HeadGroups * s.splits};
        for (int pass = 0; pass < kPasses; ++pass) {
            constexpr int kTailSplits = Rows > 1 ? 3 : kMaxSplits;
            merge_to_ctx<kC, kTailSplits>(s, src, static_cast<int>(s.splits), row_head(pass), row_dim(pass), true);
        }
    }

    // E2 fan-in: splits 0..S-2 publish their partial and a flag; split S-1
    // polls all flags at once (one thread each), resets them and merges.
    __device__ static void fan_in(const State& s) {
        const std::uint32_t last = s.splits - 1;
        if (s.split != last) {
            write_own_partial(s, partials(s)[slot(s, s.split)]);
            __threadfence();
            barrier();
            if (threadIdx.x == 0) st_release_gpu(flags(s) + slot(s, s.split), 1u);
            return;
        }
        if (threadIdx.x < last) {
            std::uint32_t* f = flags(s) + slot(s, threadIdx.x);
            wait_flag(f);
            st_relaxed_gpu(f, 0u);
        }
        barrier();
        __threadfence();
        const GlobalSource<Heads> src{partials(s) + slot(s, 0), static_cast<int>(last), {s.staging, s.ml}};
        for (int pass = 0; pass < kPasses; ++pass) {
            merge_to_ctx<kC, kMaxSplits>(s, src, static_cast<int>(s.splits), row_head(pass), row_dim(pass), true);
        }
    }

    // E2: split k waits for split k-1's running partial, merges its own and
    // passes the result on; the last split runs the epilogue.
    __device__ static void chain(const State& s) {
        auto* all = partials(s);
        if (s.split == 0) {
            write_own_partial(s, all[slot(s, 0)]);
            __threadfence();
            barrier();
            if (threadIdx.x == 0) st_release_gpu(flags(s) + slot(s, 0), 1u);
            return;
        }
        if (threadIdx.x == 0) {
            std::uint32_t* f = flags(s) + slot(s, s.split - 1);
            wait_flag(f);
            st_relaxed_gpu(f, 0u);
        }
        barrier();
        __threadfence();
        const ChainSource<Heads> src{all + slot(s, s.split - 1), {s.staging, s.ml}};
        if (s.split + 1 < s.splits) {
            for (int pass = 0; pass < kPasses; ++pass) {
                float4 acc[kC];
                float mm, lsum;
                merge_chunks<kC, 2>(src, 2, row_head(pass), row_dim(pass), acc, mm, lsum);
                store_partial_chunks<Heads, kC>(all[slot(s, s.split)], row_head(pass), row_dim(pass), acc, mm, lsum);
            }
            __threadfence();
            barrier();
            if (threadIdx.x == 0) st_release_gpu(flags(s) + slot(s, s.split), 1u);
            return;
        }
        for (int pass = 0; pass < kPasses; ++pass) merge_to_ctx<kC, 2>(s, src, 2, row_head(pass), row_dim(pass), true);
    }

    // E1 (pull): after a cluster barrier, CTA r merges groups [r G / S,
    // (r + 1) G / S) of every rank's staging over DSM. A lane issues all its
    // remote loads (stats and O of every split) before using any, so the merge
    // costs one DSM round trip. The second cluster barrier keeps the stagings
    // alive until every rank has read them: a lane arrives on it once its
    // values are in registers and waits only after writing ctx, so the barrier
    // overlaps the epilogue instead of following it.
    __device__ static void cluster_pull(const State& s) {
        TAIL_CYC(0);
        cluster_arrive_release();
        cluster_wait_acquire();
        TAIL_CYC(1);
        const int splits = static_cast<int>(s.splits);
        const int rank = static_cast<int>(cluster_rank());
        // Align cluster slices to 128-element blocks (4 x 32-elem groups = 32 float4 chunks)
        // so both 1x32 MXFP8 and 1x128 FP32-scale epilogues stay 100% intra-block!
        constexpr int kBlocks128 = kGroups / 4;
        const int begin = (rank * kBlocks128 / splits) * 32;
        const int end = ((rank + 1) * kBlocks128 / splits) * 32;
        if (end - begin > Threads) {
            pull_chunks<2>(s, splits, begin + 2 * static_cast<int>(threadIdx.x), end);
        } else {
            pull_chunks<1>(s, splits, begin + static_cast<int>(threadIdx.x), end);
        }
        TAIL_CYC(3);
    }

    template <int C>
    __device__ static void pull_chunks(const State& s, int splits, int chunk, int end) {
        const bool active = chunk < end;
        // With one chunk per lane, the 8 lanes of a shuffle group cover one
        // 32-dim group of one head (slices start at multiples of 8 chunks) and
        // share its stats; with two, a group can straddle heads and every lane
        // reads its own.
        const int head = min(chunk / (kDim / 4), Heads - 1);
        const int dim0 = active ? (chunk % (kDim / 4)) * 4 : 0;
        const std::uint32_t staging = shared_address(s.staging) + 4u * staging_offset(head, dim0);
        const std::uint32_t stats = shared_address(s.ml) + 4u * head;
        float4 v[kMaxSplits][C];
        #pragma unroll
        for (int k = 0; k < kMaxSplits; ++k) {
            if (active && k < splits) {
                const std::uint32_t st = map_rank(staging, k);
                #pragma unroll
                for (int c = 0; c < C; ++c) v[k][c] = ld_cluster_f4_free(st + 16u * c);
            }
        }
        float m[kMaxSplits];
        float l[kMaxSplits];
        if constexpr (C == 1) {
            // Lane q of a group fetches the stats of splits q and q + 8.
            static_assert(kMaxSplits <= 16);
            const int q = static_cast<int>(threadIdx.x) & 7;
            float m_lane[2], l_lane[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int k = q + 8 * i;
                m_lane[i] = -INFINITY;
                l_lane[i] = 0.0f;
                if (k < splits) {
                    const std::uint32_t ml = map_rank(stats, k);
                    m_lane[i] = ld_cluster_f32_free(ml);
                    l_lane[i] = ld_cluster_f32_free(ml + 4u * Heads);
                }
            }
            const int base = static_cast<int>(threadIdx.x) & 31 & ~7;
            #pragma unroll
            for (int k = 0; k < kMaxSplits; ++k) {
                m[k] = __shfl_sync(0xffffffffu, m_lane[k / 8], base + k % 8);
                l[k] = __shfl_sync(0xffffffffu, l_lane[k / 8], base + k % 8);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < kMaxSplits; ++k) {
                if (active && k < splits) {
                    const std::uint32_t ml = map_rank(stats, k);
                    m[k] = ld_cluster_f32_free(ml);
                    l[k] = ld_cluster_f32_free(ml + 4u * Heads);
                }
            }
        }
        float mm = -INFINITY;
        #pragma unroll
        for (int k = 0; k < kMaxSplits; ++k) {
            if (active && k < splits) mm = fmaxf(mm, m[k]);
        }
        const float mu = mm == -INFINITY ? 0.0f : mm;
        float lsum = 0.0f;
        float4 acc[C];
        #pragma unroll
        for (int c = 0; c < C; ++c) acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int k = 0; k < kMaxSplits; ++k) {
            if (active && k < splits) {
                const float a = exp2f(m[k] - mu);
                lsum = fmaf(l[k], a, lsum);
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    acc[c].x = fmaf(v[k][c].x, a, acc[c].x);
                    acc[c].y = fmaf(v[k][c].y, a, acc[c].y);
                    acc[c].z = fmaf(v[k][c].z, a, acc[c].z);
                    acc[c].w = fmaf(v[k][c].w, a, acc[c].w);
                }
            }
        }
        TAIL_CYC(2);
        // Every remote value has reached a register before the arrive: the
        // operands tie it to the last results computed from them.
        // pull_chunks is instantiated for C = 1 and C = 2, so the barrier is
        // issued from two code locations: use the non-aligned forms.
        asm volatile("barrier.cluster.arrive.relaxed;" ::"f"(lsum), "f"(acc[0].x), "f"(acc[C - 1].w) : "memory");
        store_ctx_chunks<kCtxHeads, C>(s.args.out, s.row, static_cast<int>(head_group()) * Heads + head, dim0, acc, mm,
                                       lsum, s.sink2[head], s.rope, active);
        TAIL_CYC(4);
        asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
    }

    // E1 (push): after a cluster barrier (every CTA's spare region is free),
    // each CTA bulk-copies its slice for owner r and its (m, l) into r's
    // spare region; r waits on its own mbarrier and merges locally.
    __device__ static void cluster_push(const State& s) {
        const int splits = static_cast<int>(s.splits);
        const int rank = static_cast<int>(cluster_rank());
        constexpr int kBlocks128 = kGroups / 4;
        const int max_groups = ((kBlocks128 + splits - 1) / splits) * 4;
        const int slice_floats = max_groups * kStagingGroupStride;
        float* slices = s.spare;
        float* ml = slices + splits * slice_floats;
        auto* barrier_word = reinterpret_cast<std::uint64_t*>(ml + splits * 2 * Heads + 2);
        const int begin = (rank * kBlocks128 / splits) * 4;
        const int end = ((rank + 1) * kBlocks128 / splits) * 4;
        if (threadIdx.x == 0) {
            mbarrier_init(barrier_word, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        cluster_arrive_release();
        cluster_wait_acquire();
        if (threadIdx.x == 0) {
            mbarrier_arrive_expect_tx(barrier_word, static_cast<std::uint32_t>(
                                                        splits * ((end - begin) * kStagingGroupStride + 2 * Heads) * 4));
        }
        if (threadIdx.x < static_cast<unsigned>(splits)) {
            const int owner = static_cast<int>(threadIdx.x);
            const int ob = (owner * kBlocks128 / splits) * 4;
            const int oe = ((owner + 1) * kBlocks128 / splits) * 4;
            const std::uint32_t remote_barrier = remote_address(barrier_word, owner);
            bulk_copy_to_cluster(remote_address(slices + rank * slice_floats, owner),
                                 s.staging + ob * kStagingGroupStride,
                                 static_cast<std::uint32_t>((oe - ob) * kStagingGroupStride * 4), remote_barrier);
            bulk_copy_to_cluster(remote_address(ml + rank * 2 * Heads, owner), s.ml, 2 * Heads * 4, remote_barrier);
        }
        mbarrier_wait(barrier_word, 0);
        const ReceivedSource<Heads> src{slices, ml, slice_floats, begin};
        const int first = begin * 8;
        const int last = end * 8;
        if (last - first > Threads) {
            const int chunk = first + 2 * static_cast<int>(threadIdx.x);
            merge_to_ctx<2, kMaxSplits>(s, src, splits, chunk / (kDim / 4), (chunk % (kDim / 4)) * 4, chunk < last);
        } else {
            const int chunk = first + static_cast<int>(threadIdx.x);
            merge_to_ctx<1, kMaxSplits>(s, src, splits, chunk / (kDim / 4), (chunk % (kDim / 4)) * 4, chunk < last);
        }
        if (threadIdx.x < static_cast<unsigned>(splits)) bulk_commit_and_wait_all();
    }

    // E4: the split's unnormalized O and (m, l) go to the consumer.
    __device__ static void deferred(const State& s) {
        const auto& out = s.args.out;
        const LocalSource<Heads> own{s.staging, s.ml};
        const std::size_t base = (static_cast<std::size_t>(s.split) * out.partial_rows + s.row);
        for (int pass = 0; pass < kPasses; ++pass) {
            const int head = row_head(pass);
            const int dim0 = row_dim(pass);
            const int ctx_head = static_cast<int>(head_group()) * Heads + head;
            float4* dst = reinterpret_cast<float4*>(out.partial_o + base * kCtxHeads * kDim + ctx_head * kDim + dim0);
            #pragma unroll
            for (int c = 0; c < kC; ++c) dst[c] = own.o(0, head, dim0 + 4 * c);
            if (dim0 == 0) out.partial_ml[base * kCtxHeads + ctx_head] = make_float2(own.m(0, head), own.l(0, head));
        }
    }

    // E3 over the resident slot ring (SplitConfig::resident = 1).
    // flags: counters [P / S], then slot states [P] (1 = holds a partial).
    __device__ static void last_cta_slots(const State& s) {
        const std::uint32_t P = gridDim.x;
        const std::uint32_t pairs = P / s.splits;
        auto* flag_words = reinterpret_cast<std::uint32_t*>(s.args.workspace);
        auto* all = reinterpret_cast<Partial<Heads>*>(s.args.workspace + resident_flag_bytes(P, s.splits));
        auto slot_of = [&](std::uint32_t k) { return (s.row * s.splits + k) % P; };
        std::uint32_t* state = flag_words + pairs + slot_of(s.split);
        if (threadIdx.x == 0) {
            wait_free(state);
            st_relaxed_gpu(state, 1u);
        }
        barrier();
        write_own_partial(s, all[slot_of(s.split)]);
        __threadfence();
        barrier();
        if (threadIdx.x == 0) {
            std::uint32_t* counter = flag_words + s.row % pairs;
            const std::uint32_t arrived = atomicAdd(counter, 1u);
            const bool last = arrived == s.splits - 1;
            if (last) *counter = 0;
            *s.flag = last ? 1u : 0u;
        }
        barrier();
        if (*s.flag == 0) return;
        __threadfence();
        // The merger reads every slot of the row (the own one from shared memory).
        const SlotSource src{all, s.row * s.splits, P, static_cast<int>(s.split), {s.staging, s.ml}};
        for (int pass = 0; pass < kPasses; ++pass) {
            merge_to_ctx<kC, kMaxSplits>(s, src, static_cast<int>(s.splits), row_head(pass), row_dim(pass), true);
        }
        barrier();
        if (threadIdx.x < s.splits) st_release_gpu(flag_words + pairs + slot_of(threadIdx.x), 0u);
    }

    struct SlotSource {
        const Partial<Heads>* all;
        std::uint32_t first_item;
        std::uint32_t slots;
        int local;
        LocalSource<Heads> own;
        __device__ const Partial<Heads>& at(int k) const { return all[(first_item + k) % slots]; }
        __device__ float m(int k, int h) const { return k == local ? own.m(0, h) : __ldcg(&at(k).m[h]); }
        __device__ float l(int k, int h) const { return k == local ? own.l(0, h) : __ldcg(&at(k).l[h]); }
        __device__ float4 o(int k, int h, int d) const {
            return k == local ? own.o(0, h, d) : __ldcg(reinterpret_cast<const float4*>(&at(k).o[h][d]));
        }
    };

    __device__ static void wait_free(const std::uint32_t* p) {
        while (ld_acquire_gpu(p) != 0) {
        }
    }

    __host__ __device__ static std::size_t resident_flag_bytes(std::uint32_t slots, std::uint32_t splits) {
        return ((slots / splits + slots) * sizeof(std::uint32_t) + 255) / 256 * 256;
    }
    static std::size_t resident_workspace_bytes(std::uint32_t slots, std::uint32_t splits) {
        return resident_flag_bytes(slots, splits) + static_cast<std::size_t>(slots) * sizeof(Partial<Heads>);
    }

    template <SparseMlaReduce Reduce, int Resident = 0>
    __device__ static void run(const State& s) {
        if constexpr (Reduce == SparseMlaReduce::deferred) {
            deferred(s);
        } else {
            if (s.splits == 1) {
                local(s);
            } else if constexpr (Reduce == SparseMlaReduce::cluster) {
                cluster_pull(s);
            } else if constexpr (Reduce == SparseMlaReduce::cluster_push) {
                cluster_push(s);
            } else if constexpr (Reduce == SparseMlaReduce::chain) {
                chain(s);
            } else if constexpr (Reduce == SparseMlaReduce::fan_in) {
                fan_in(s);
            } else if constexpr (Resident == 1) {
                last_cta_slots(s);
            } else {
                last_cta(s);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Item schedules (SplitConfig::resident). Every thread of the CTA calls
// first() once, begin() at the start of each item (between the two CTA
// barriers) and next() after each item, in the same order.

// One CTA per (row, split): blockIdx.
struct SingleItem {
    std::uint32_t rows;
    std::uint32_t row_base = 0;
    __device__ bool first(std::uint32_t& row, std::uint32_t& split) const {
        row = row_base + blockIdx.x;
        split = blockIdx.y;
        return row < rows;
    }
    __device__ void begin() const {}
    __device__ bool next(std::uint32_t&, std::uint32_t&) const { return false; }
};

// resident = 1: item i on CTA i % P, rounds of P items.
struct SlotSchedule {
    const KernelArguments& args;
    std::uint32_t rows;
    std::uint32_t item = 0;
    __device__ bool first(std::uint32_t& row, std::uint32_t& split) {
        item = blockIdx.x;
        return set(row, split);
    }
    __device__ void begin() const {}
    __device__ bool next(std::uint32_t& row, std::uint32_t& split) {
        item += gridDim.x;
        return set(row, split);
    }
    __device__ bool set(std::uint32_t& row, std::uint32_t& split) const {
        row = item / args.splits;
        split = item % args.splits;
        return row < rows;
    }
};

// resident = 2: cluster c starts on row c, then takes tickets C, C + 1, ...
// The leader (rank 0, thread 0) fetches the next ticket when an item begins
// and broadcasts it when the item ends; the last cluster to run out resets
// the counter. queue: two workspace words; row_slot: a shared word.
template <bool Cluster>
struct RowQueueSchedule {
    std::uint32_t rows;
    std::uint32_t* queue;
    std::uint32_t* row_slot;
    std::uint32_t ticket = 0;
    __device__ bool leader() const { return blockIdx.y == 0 && threadIdx.x == 0; }
    __device__ bool first(std::uint32_t& row, std::uint32_t& split) const {
        row = blockIdx.x;
        split = blockIdx.y;
        return row < rows;
    }
    __device__ void begin() {
        if (leader()) ticket = gridDim.x + atomicAdd(queue, 1u);
    }
    __device__ bool next(std::uint32_t& row, std::uint32_t&) {
        if constexpr (Cluster) {
            if (leader()) {
                for (std::uint32_t r = 0; r < gridDim.y; ++r) {
                    asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(remote_address(row_slot, r)), "r"(ticket)
                                 : "memory");
                }
            }
            cluster_arrive_release();
            cluster_wait_acquire();
        } else {
            if (leader()) *row_slot = ticket;
            cta_barrier();
        }
        row = *row_slot;
        if constexpr (Cluster) {
            cluster_arrive_release();
            cluster_wait_acquire();
        } else {
            cta_barrier();
        }
        const bool more = row < rows;
        // Clusters in the capacity tail never acquire a ticket.
        const std::uint32_t participants = rows < gridDim.x ? rows : gridDim.x;
        if (!more && leader() && atomicAdd(queue + 1, 1u) == participants - 1) {
            queue[0] = 0;
            queue[1] = 0;
        }
        return more;
    }
};

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
