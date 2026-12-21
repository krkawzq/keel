#pragma once

// Streaming mma.sync m16n8k16 BF16 -> FP32 LM Head for small T (T <= 32).
// Vocabulary shard as M operand (swap-AB), token rows as N.
// Supports both full FP32 logit writeback (FUSE_ARGMAX=false) and fused local
// greedy argmax (FUSE_ARGMAX=true) that skips [T, W] FP32 HBM writeback.

#include <cfloat>
#include <cstdint>

#include <cuda_runtime.h>
#include <math_constants.h>

namespace keel_deepseek_v41::lm_head::detail {

inline constexpr int kBMDefault = 128;
inline constexpr int kBKDefault = 64;
inline constexpr int kThreadsDefault = 256;
inline constexpr int kK = 5120;

struct PlaceholderParams {
    const std::uint16_t* x;
    std::uint64_t x_stride;
    const std::uint16_t* w;
    float* logits;
    std::uint64_t logits_stride;
    const std::uint32_t* device_rows;
    std::uint32_t host_rows;
    std::uint32_t rows_after_wait;  // 1: device_rows comes from the direct predecessor.
    int width;
    // Fused local greedy argmax fields (used when FUSE_ARGMAX=true).
    float* out_vals;
    std::int32_t* out_ids;
    std::uint64_t* argmax_partials;
    std::uint32_t* argmax_counters;
    int argmax_partials_stride;
    int vocab_begin;
    int total_vocab;
    int block_size;
    int active_steps;
    const std::uint32_t* banned_bitmask;
    int banned_is_global;
    int banned_words;
    // Per-row grammar / dynamic ban / forced-row skip fields (all optional / nullptr = off).
    const std::int32_t* grammar_bitmask;
    int grammar_stride_words;
    int grammar_capacity;
    int bitmask_is_sharded;
    int bitmask_per_row;
    const std::uint8_t* grammar_active;
    int grammar_active_capacity;
    const std::int32_t* dynamic_banned_tokens;
    int dynamic_banned_capacity;
    const std::int32_t* row_requests;
    const std::int32_t* forced_tokens;
    int forced_tokens_capacity;
    const std::int32_t* any_unforced_row_dev;
    int keep_l2;
    std::uint32_t* local_row_max_ord;  // [T] uint32 ordered_score of max finite local logit (0 = none)
};

__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16(std::uint32_t dst, const void* src, std::uint32_t src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void store_f32_cs(float* dst, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" ::"l"(dst), "f"(v) : "memory");
}
__device__ __forceinline__ void store_f32_wb(float* dst, float v) {
    asm volatile("st.global.wb.f32 [%0], %1;" ::"l"(dst), "f"(v) : "memory");
}
__device__ __forceinline__ void store_f32(float* dst, float v, bool keep_l2) {
    if (keep_l2) {
        store_f32_wb(dst, v);
    } else {
        store_f32_cs(dst, v);
    }
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ std::uint32_t load_rows(const std::uint32_t* p) {
    std::uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void ldmatrix_x4(std::uint32_t addr, std::uint32_t& r0, std::uint32_t& r1,
                                            std::uint32_t& r2, std::uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(std::uint32_t addr, std::uint32_t& r0, std::uint32_t& r1) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t ph_ordered_score(std::uint32_t bits) {
    const bool is_nan = (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0;
    if (is_nan) return 0xffffffffu;
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float ph_decode_score(std::uint32_t ord) {
    if (ord == 0xffffffffu) return CUDART_NAN_F;
    const std::uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
    return __uint_as_float(bits);
}

__device__ __forceinline__ std::uint64_t ph_make_key(float val, std::uint32_t token) {
    return (static_cast<std::uint64_t>(ph_ordered_score(__float_as_uint(val))) << 32) |
           static_cast<std::uint32_t>(~token);
}

__device__ __forceinline__ std::uint64_t ph_key_max(std::uint64_t a, std::uint64_t b) {
    return a > b ? a : b;
}

template <int BK>
__device__ __forceinline__ std::uint32_t swz(int row, int chunk) {
    static_assert(BK % 64 == 0);
    return static_cast<std::uint32_t>(row * (BK * 2) + ((chunk ^ (row & 7)) << 4));
}

template <int BM, int BN, int STAGES, int BK = kBKDefault>
constexpr int placeholder_smem_bytes() {
    return STAGES * (BM + BN) * BK * 2;
}

__device__ __forceinline__ std::int32_t ph_load_i32(const std::int32_t* p) {
    std::int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ std::uint8_t ph_load_u8(const std::uint8_t* p) {
    std::uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return static_cast<std::uint8_t>(v);
}

struct PhTokMeta {
    std::int32_t g_idx;      // >= 0 iff grammar_bitmask is active for this row; -1 otherwise.
    std::int32_t forced_tok; // >= 0 iff row has a valid forced token; -1 otherwise.
    std::int32_t skip_proj;  // 1 iff row is forced or an inactive padding row under all_forced_hint.
    std::int32_t dban[4];    // 4 dynamic banned global token IDs (-1 = unused).
};

__device__ __forceinline__ bool ph_is_static_banned_local(const PlaceholderParams& p, int local_v) {
    if (p.banned_bitmask == nullptr) return false;
    const int bit = (p.banned_is_global != 0) ? (p.vocab_begin + local_v) : local_v;
    const int w_idx = bit >> 5;
    if (w_idx < 0 || w_idx >= p.banned_words) return false;
    return (((__ldg(p.banned_bitmask + w_idx) >> (bit & 31)) & 1u) != 0u);
}

__device__ __forceinline__ void ph_load_tok_meta_into(
    const PlaceholderParams& p, int row, bool all_forced_hint, PhTokMeta& dst) {
    const int req = (p.row_requests != nullptr) ? ph_load_i32(p.row_requests + row) : row;
    const int g_idx = (p.bitmask_per_row != 0) ? row : req;
    std::int32_t d0 = -1, d1 = -1, d2 = -1, d3 = -1;
    if (p.dynamic_banned_tokens != nullptr && req >= 0 && req < p.dynamic_banned_capacity) {
        const std::int32_t* dban = p.dynamic_banned_tokens + static_cast<std::size_t>(req) * 4;
        d0 = ph_load_i32(dban + 0);
        d1 = ph_load_i32(dban + 1);
        d2 = ph_load_i32(dban + 2);
        d3 = ph_load_i32(dban + 3);
    }
    dst.dban[0] = d0;
    dst.dban[1] = d1;
    dst.dban[2] = d2;
    dst.dban[3] = d3;

    bool row_inactive = false;
    if (g_idx < 0) {
        row_inactive = true;
    } else if (p.grammar_active != nullptr) {
        row_inactive = (g_idx >= p.grammar_active_capacity) || (ph_load_u8(p.grammar_active + g_idx) == 0u);
    } else if (p.row_requests != nullptr && req < 0) {
        row_inactive = true;
    }

    std::int32_t out_ftok = -1;
    std::int32_t skip_proj = 0;
    if (row_inactive) {
        if (all_forced_hint) {
            skip_proj = 1;
        }
    } else if (p.forced_tokens != nullptr && g_idx < p.forced_tokens_capacity) {
        const std::int32_t ftok = ph_load_i32(p.forced_tokens + g_idx);
        const bool in_bounds = (ftok >= 0 && ftok < p.total_vocab);
        const bool dyn_banned = (ftok == d0 || ftok == d1 || ftok == d2 || ftok == d3);
        bool static_banned = false;
        if (in_bounds && p.banned_bitmask != nullptr) {
            if (p.banned_is_global != 0) {
                const int w_idx = ftok >> 5;
                static_banned = (w_idx < 0 || w_idx >= p.banned_words) ||
                                (((__ldg(p.banned_bitmask + w_idx) >> (ftok & 31)) & 1u) != 0u);
            } else if (ftok >= p.vocab_begin && ftok < p.vocab_begin + p.width) {
                const int local_v = ftok - p.vocab_begin;
                static_banned = (((__ldg(p.banned_bitmask + (local_v >> 5)) >> (local_v & 31)) & 1u) != 0u);
            } else {
                // Legacy local-only banned_bitmask covers only this shard; non-owner ranks
                // conservatively project so a statically banned forced token is never skipped.
                static_banned = true;
            }
        }
        if (in_bounds && !dyn_banned && !static_banned) {
            out_ftok = ftok;
            skip_proj = 1;
        }
    }
    dst.forced_tok = out_ftok;
    dst.skip_proj = skip_proj;
    dst.g_idx = (p.grammar_bitmask != nullptr && !row_inactive && g_idx >= 0 && g_idx < p.grammar_capacity)
                    ? g_idx
                    : -1;
}

__device__ __forceinline__ void ph_emit_forced_output(
    const PlaceholderParams& p, int row, std::int32_t ftok) {
    if (ftok >= p.vocab_begin && ftok < p.vocab_begin + p.width) {
        p.out_vals[row] = FLT_MAX;
        p.out_ids[row] = ftok;
    } else {
        p.out_vals[row] = -CUDART_INF_F;
        p.out_ids[row] = -1;
    }
}

__device__ __forceinline__ std::uint32_t ph_load_gram_word(
    const PlaceholderParams& p, int g_idx, int w_idx) {
    if (w_idx < 0 || w_idx >= p.grammar_stride_words) return 0u;
    const std::int32_t* g_row = p.grammar_bitmask + static_cast<std::size_t>(g_idx) * p.grammar_stride_words;
    return static_cast<std::uint32_t>(ph_load_i32(g_row + w_idx));
}

template <int kBM, int BN, int WM, int STAGES, int kThreads, int kBK = kBKDefault, bool FUSE_ARGMAX = false>
__global__ void __launch_bounds__(kThreads, 2) lm_head_placeholder_kernel(const PlaceholderParams p) {
    static_assert(kThreads / 32 % WM == 0);
    constexpr int WN = kThreads / 32 / WM;
    constexpr int WTM = kBM / WM;
    constexpr int WTN = BN / WN;
    static_assert(WTM % 16 == 0 && WTN % 8 == 0);
    constexpr int MT = WTM / 16;
    constexpr int NT = WTN / 8;
    static_assert(NT == 1 || NT % 2 == 0);
    constexpr int kKTiles = kK / kBK;
    constexpr int CPR = kBK / 8;
    static_assert(kK % kBK == 0 && STAGES >= 2 && STAGES <= kKTiles);
    constexpr int A_STAGE = kBM * kBK * 2;
    constexpr int B_STAGE = BN * kBK * 2;

    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ std::uint32_t s_is_last;
    __shared__ PhTokMeta s_meta[BN];
    __shared__ std::uint32_t s_any_unforced_tile;
    const std::uint32_t a_base = smem_u32(smem);
    const std::uint32_t b_base = a_base + STAGES * A_STAGE;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WM;
    const int wn = warp / WM;
    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * kBM;

    const bool has_forced_ctrl = (p.any_unforced_row_dev != nullptr || p.forced_tokens != nullptr);

    std::uint32_t rows = 0;
    if (!p.rows_after_wait) {
        rows = p.device_rows != nullptr ? load_rows(p.device_rows) : p.host_rows;
        if (n0 >= static_cast<int>(rows)) {
            pdl_wait();
            pdl_trigger();
            return;
        }
    }

    auto load_a = [&](int stage, int kt) {
        const std::uint32_t dst = a_base + stage * A_STAGE;
        static_assert(kBM * CPR % kThreads == 0);
#pragma unroll
        for (int i = 0; i < kBM * CPR / kThreads; ++i) {
            const int idx = tid + i * kThreads;
            const int r = idx / CPR;
            const int c = idx % CPR;
            const int vrow = m0 + r;
            const bool ok = vrow < p.width;
            const std::uint16_t* src = p.w + static_cast<std::uint64_t>(ok ? vrow : 0) * kK + kt * kBK + c * 8;
            cp_async_16(dst + swz<kBK>(r, c), src, ok ? 16u : 0u);
        }
    };

    if (!has_forced_ctrl) {
        // Baseline fast path: prefetch first STAGES-1 weight slots before pdl_wait to overlap predecessor.
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) load_a(s, s);
        cp_async_commit();
    }

    pdl_wait();

    if (p.rows_after_wait) {
        rows = p.device_rows != nullptr ? load_rows(p.device_rows) : p.host_rows;
        if (n0 >= static_cast<int>(rows)) {
            if (!has_forced_ctrl) cp_async_wait_all();
            pdl_trigger();
            return;
        }
    }

    const bool has_mask_meta =
        has_forced_ctrl || (p.grammar_bitmask != nullptr) || (p.dynamic_banned_tokens != nullptr);
    const bool all_forced_hint =
        (p.any_unforced_row_dev != nullptr && ph_load_i32(p.any_unforced_row_dev) == 0);

    if (has_forced_ctrl && p.forced_tokens == nullptr) {
        // Caller-only any_unforced_row_dev fast-exit when no forced_tokens table is attached.
        if (all_forced_hint) {
            pdl_trigger();
            return;
        }
    }

    if (has_mask_meta) {
        if (tid == 0) s_any_unforced_tile = 0u;
        __syncthreads();
        if (tid < BN) {
            const int row = n0 + tid;
            if (row < static_cast<int>(rows)) {
                ph_load_tok_meta_into(p, row, all_forced_hint, s_meta[tid]);
                if (s_meta[tid].skip_proj == 0) {
                    atomicOr(&s_any_unforced_tile, 1u);
                }
            } else {
                s_meta[tid] = PhTokMeta{-1, -1, 1, {-1, -1, -1, -1}};
            }
        }
        __syncthreads();
        if (has_forced_ctrl && s_any_unforced_tile == 0u) {
            // Every active row in this tile is forced or inactive padding -> skip W_head!
            if constexpr (FUSE_ARGMAX) {
                if (blockIdx.y == 0 && tid < BN && n0 + tid < static_cast<int>(rows)) {
                    if (s_meta[tid].forced_tok >= 0) {
                        ph_emit_forced_output(p, n0 + tid, s_meta[tid].forced_tok);
                    } else {
                        p.out_vals[n0 + tid] = -CUDART_INF_F;
                        p.out_ids[n0 + tid] = -1;
                    }
                }
                __syncthreads();
            }
            pdl_trigger();
            return;
        }
    }

    if constexpr (!FUSE_ARGMAX) {
        pdl_trigger();
    }

    if (has_forced_ctrl) {
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) load_a(s, s);
        cp_async_commit();
    }

    auto load_b = [&](int stage, int kt) {
        const std::uint32_t dst = b_base + stage * B_STAGE;
        for (int idx = tid; idx < BN * CPR; idx += kThreads) {
            const int r = idx / CPR;
            const int c = idx % CPR;
            const int t = n0 + r;
            const bool ok = (t < static_cast<int>(rows)) && (!has_forced_ctrl || s_meta[r].skip_proj == 0);
            const int src_t = (p.active_steps > 0 && p.active_steps < p.block_size)
                ? ((t / p.active_steps) * p.block_size + (t % p.active_steps))
                : t;
            const std::uint16_t* src = p.x + static_cast<std::uint64_t>(ok ? src_t : 0) * p.x_stride + kt * kBK + c * 8;
            cp_async_16(dst + swz<kBK>(r, c), src, ok ? 16u : 0u);
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_b(s, s);
        cp_async_commit();
    }

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    for (int kt = 0; kt < kKTiles; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int next = kt + STAGES - 1;
        if (next < kKTiles) {
            load_a(next % STAGES, next);
            load_b(next % STAGES, next);
        }
        cp_async_commit();

        const int stage = kt % STAGES;
        const std::uint32_t a_stage = a_base + stage * A_STAGE;
        const std::uint32_t b_stage = b_base + stage * B_STAGE;
#pragma unroll
        for (int ks = 0; ks < kBK / 16; ++ks) {
            std::uint32_t af[MT][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = wm * WTM + i * 16 + (lane & 15);
                const int c = ks * 2 + (lane >> 4);
                ldmatrix_x4(a_stage + swz<kBK>(r, c), af[i][0], af[i][1], af[i][2], af[i][3]);
            }
            std::uint32_t bf[NT][2];
            if constexpr (NT == 1) {
                const int r = wn * WTN + (lane & 7);
                const int c = ks * 2 + ((lane >> 3) & 1);
                ldmatrix_x2(b_stage + swz<kBK>(r, c), bf[0][0], bf[0][1]);
            } else {
#pragma unroll
                for (int j = 0; j < NT; j += 2) {
                    const int r = wn * WTN + j * 8 + ((lane >> 4) << 3) + (lane & 7);
                    const int c = ks * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b_stage + swz<kBK>(r, c), bf[j][0], bf[j][1], bf[j + 1][0], bf[j + 1][1]);
                }
            }
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) mma_bf16(acc[i][j], af[i], bf[j][0], bf[j][1]);
        }
    }
    cp_async_wait_all();

    if constexpr (!FUSE_ARGMAX) {
        const bool has_sban = (p.banned_bitmask != nullptr);
        const bool keep_l2 = (p.keep_l2 != 0);
        const bool track_row_max = (p.local_row_max_ord != nullptr);
        const int g = lane >> 2;
        const int tl = lane & 3;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int tn = n0 + wn * WTN + j * 8 + 2 * tl;
            float rmax0 = -CUDART_INF_F;
            float rmax1 = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int vm = m0 + wm * WTM + i * 16 + g;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int v = vm + (e >> 1) * 8;
                    const int t = tn + (e & 1);
                    const int lt = t - n0;
                    if (v < p.width && t < static_cast<int>(rows) &&
                        (!has_forced_ctrl || s_meta[lt].skip_proj == 0)) {
                        const float out_v = (has_sban && ph_is_static_banned_local(p, v)) ? -CUDART_INF_F : acc[i][j][e];
                        store_f32(&p.logits[static_cast<std::uint64_t>(t) * p.logits_stride + v], out_v, keep_l2);
                        if (track_row_max && isfinite(out_v)) {
                            if ((e & 1) == 0) {
                                rmax0 = fmaxf(rmax0, out_v);
                            } else {
                                rmax1 = fmaxf(rmax1, out_v);
                            }
                        }
                    }
                }
            }
            if (track_row_max) {
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 4));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 8));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 16));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 4));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 8));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 16));
                if (g == 0) {
                    const int t0 = tn;
                    const int t1 = tn + 1;
                    if (t0 < static_cast<int>(rows) && (!has_forced_ctrl || s_meta[t0 - n0].skip_proj == 0) &&
                        isfinite(rmax0)) {
                        atomicMax(&p.local_row_max_ord[t0], ph_ordered_score(__float_as_uint(rmax0)));
                    }
                    if (t1 < static_cast<int>(rows) && (!has_forced_ctrl || s_meta[t1 - n0].skip_proj == 0) &&
                        isfinite(rmax1)) {
                        atomicMax(&p.local_row_max_ord[t1], ph_ordered_score(__float_as_uint(rmax1)));
                    }
                }
            }
        }
    } else {
        // Reuse dynamic SMEM for [WM, BN] warp-reduced primary keys.
        __syncthreads();
        std::uint64_t* s_keys = reinterpret_cast<std::uint64_t*>(smem);
        const int g = lane >> 2;
        const int tl = lane & 3;
        const bool has_gram = (p.grammar_bitmask != nullptr);
        const bool has_dban = (p.dynamic_banned_tokens != nullptr);

        auto upd = [](float& bv, int& bi, float v, int id) {
            if (bi < 0 || (!isnan(bv) && !(v <= bv))) {
                bv = v;
                bi = id;
            }
        };

#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int local_t0 = wn * WTN + j * 8 + 2 * tl;
            const int local_t1 = local_t0 + 1;
            const bool tok0_ok = (n0 + local_t0) < static_cast<int>(rows) &&
                                 (!has_forced_ctrl || s_meta[local_t0].skip_proj == 0);
            const bool tok1_ok = (n0 + local_t1) < static_cast<int>(rows) &&
                                 (!has_forced_ctrl || s_meta[local_t1].skip_proj == 0);
            const int gidx0 = has_gram ? s_meta[local_t0].g_idx : -1;
            const int gidx1 = has_gram ? s_meta[local_t1].g_idx : -1;
            const PhTokMeta m0_meta = has_dban ? s_meta[local_t0] : PhTokMeta{-1, -1, 0, {-1, -1, -1, -1}};
            const PhTokMeta m1_meta = has_dban ? s_meta[local_t1] : PhTokMeta{-1, -1, 0, {-1, -1, -1, -1}};

            float bv0 = -CUDART_INF_F, bv1 = -CUDART_INF_F;
            int bi0 = -1, bi1 = -1;

#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int v0 = m0 + wm * WTM + i * 16 + g;
                const int v1 = v0 + 8;
                const int bm_base = (p.bitmask_is_sharded != 0) ? 0 : p.vocab_begin;
                const int b0 = bm_base + v0;
                const int b1 = bm_base + v1;
                const int gw0 = b0 >> 5;
                const int gw1 = b1 >> 5;
                std::uint32_t g0_w0 = 0u, g0_w1 = 0u;
                std::uint32_t g1_w0 = 0u, g1_w1 = 0u;
                if (tok0_ok && gidx0 >= 0) {
                    g0_w0 = ph_load_gram_word(p, gidx0, gw0);
                    g0_w1 = (gw1 == gw0) ? g0_w0 : ph_load_gram_word(p, gidx0, gw1);
                }
                if (tok1_ok && gidx1 >= 0) {
                    g1_w0 = ph_load_gram_word(p, gidx1, gw0);
                    g1_w1 = (gw1 == gw0) ? g1_w0 : ph_load_gram_word(p, gidx1, gw1);
                }
                if (v0 < p.width) {
                    const int gid0 = p.vocab_begin + v0;
                    const bool sban0 = ph_is_static_banned_local(p, v0);
                    if (tok0_ok && !sban0) {
                        const bool dban0 = has_dban &&
                            (gid0 == m0_meta.dban[0] || gid0 == m0_meta.dban[1] ||
                             gid0 == m0_meta.dban[2] || gid0 == m0_meta.dban[3]);
                        if (!dban0 && (gidx0 < 0 || (((g0_w0 >> (b0 & 31)) & 1u) != 0u))) {
                            upd(bv0, bi0, acc[i][j][0], gid0);
                        }
                    }
                    if (tok1_ok && !sban0) {
                        const bool dban1 = has_dban &&
                            (gid0 == m1_meta.dban[0] || gid0 == m1_meta.dban[1] ||
                             gid0 == m1_meta.dban[2] || gid0 == m1_meta.dban[3]);
                        if (!dban1 && (gidx1 < 0 || (((g1_w0 >> (b0 & 31)) & 1u) != 0u))) {
                            upd(bv1, bi1, acc[i][j][1], gid0);
                        }
                    }
                }
                if (v1 < p.width) {
                    const int gid1 = p.vocab_begin + v1;
                    const bool sban1 = ph_is_static_banned_local(p, v1);
                    if (tok0_ok && !sban1) {
                        const bool dban0 = has_dban &&
                            (gid1 == m0_meta.dban[0] || gid1 == m0_meta.dban[1] ||
                             gid1 == m0_meta.dban[2] || gid1 == m0_meta.dban[3]);
                        if (!dban0 && (gidx0 < 0 || (((g0_w1 >> (b1 & 31)) & 1u) != 0u))) {
                            upd(bv0, bi0, acc[i][j][2], gid1);
                        }
                    }
                    if (tok1_ok && !sban1) {
                        const bool dban1 = has_dban &&
                            (gid1 == m1_meta.dban[0] || gid1 == m1_meta.dban[1] ||
                             gid1 == m1_meta.dban[2] || gid1 == m1_meta.dban[3]);
                        if (!dban1 && (gidx1 < 0 || (((g1_w1 >> (b1 & 31)) & 1u) != 0u))) {
                            upd(bv1, bi1, acc[i][j][3], gid1);
                        }
                    }
                }
            }
            std::uint64_t k0 = (bi0 >= 0) ? ph_make_key(bv0, static_cast<std::uint32_t>(bi0)) : 0ull;
            std::uint64_t k1 = (bi1 >= 0) ? ph_make_key(bv1, static_cast<std::uint32_t>(bi1)) : 0ull;
            k0 = ph_key_max(k0, __shfl_xor_sync(0xffffffffu, k0, 4));
            k0 = ph_key_max(k0, __shfl_xor_sync(0xffffffffu, k0, 8));
            k0 = ph_key_max(k0, __shfl_xor_sync(0xffffffffu, k0, 16));
            k1 = ph_key_max(k1, __shfl_xor_sync(0xffffffffu, k1, 4));
            k1 = ph_key_max(k1, __shfl_xor_sync(0xffffffffu, k1, 8));
            k1 = ph_key_max(k1, __shfl_xor_sync(0xffffffffu, k1, 16));
            if (g == 0) {
                s_keys[wm * BN + local_t0] = k0;
                s_keys[wm * BN + local_t1] = k1;
            }
        }
        __syncthreads();

        if (tid < BN && n0 + tid < static_cast<int>(rows)) {
            std::uint64_t best = 0;
#pragma unroll
            for (int w_idx = 0; w_idx < WM; ++w_idx) {
                best = ph_key_max(best, s_keys[w_idx * BN + tid]);
            }
            p.argmax_partials[static_cast<std::size_t>(n0 + tid) * p.argmax_partials_stride + blockIdx.y] = best;
        }
        __syncthreads();

        if (tid == 0) {
            __threadfence();
            std::uint32_t old;
            asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                         : "=r"(old) : "l"(&p.argmax_counters[blockIdx.x]) : "memory");
            s_is_last = (old == gridDim.y - 1u) ? 1u : 0u;
        }
        __syncthreads();

        if (s_is_last != 0u) {
            const int active_n = min(BN, static_cast<int>(rows) - n0);
            const int num_m = static_cast<int>(gridDim.y);
            constexpr int kWarps = kThreads / 32;
            for (int tok = warp; tok < active_n; tok += kWarps) {
                const int t_idx = n0 + tok;
                if (has_forced_ctrl && s_meta[tok].skip_proj != 0) {
                    if (lane == 0) {
                        if (s_meta[tok].forced_tok >= 0) {
                            ph_emit_forced_output(p, t_idx, s_meta[tok].forced_tok);
                        } else {
                            p.out_vals[t_idx] = -CUDART_INF_F;
                            p.out_ids[t_idx] = -1;
                        }
                    }
                    continue;
                }
                const std::uint64_t* row =
                    p.argmax_partials + static_cast<std::size_t>(t_idx) * p.argmax_partials_stride;
                std::uint64_t best = 0;
                for (int mt = lane; mt < num_m; mt += 32) {
                    std::uint64_t val;
                    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(val) : "l"(row + mt) : "memory");
                    best = ph_key_max(best, val);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    best = ph_key_max(best, __shfl_xor_sync(0xffffffffu, best, off));
                }
                if (lane == 0) {
                    if (best != 0ull) {
                        p.out_vals[t_idx] = ph_decode_score(static_cast<std::uint32_t>(best >> 32));
                        p.out_ids[t_idx] = static_cast<std::int32_t>(~static_cast<std::uint32_t>(best));
                    } else {
                        p.out_vals[t_idx] = -CUDART_INF_F;
                        p.out_ids[t_idx] = -1;
                    }
                }
            }
            if (tid == 0) {
                p.argmax_counters[blockIdx.x] = 0u;
            }
        }
        __syncthreads();
        pdl_trigger();
    }
}

}  // namespace keel_deepseek_v41::lm_head::detail
