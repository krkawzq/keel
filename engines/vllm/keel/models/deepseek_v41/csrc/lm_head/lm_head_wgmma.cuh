#pragma once

// Hopper SM90a Warp-Specialized Persistent TMA + SS-WGMMA (HGMMA.64xNx16)
// BF16 x BF16 -> FP32 LM Head kernel family covering T = 1..1280+.
//
// Features:
// - 384 threads/CTA: 1 TMA producer WG (setmaxnreg 40) + 2 consumer WGs (setmaxnreg 232).
// - Precomputed stage WGMMA descriptors (+2 uniform offset per K-step -> zero R2UR stalls).
// - 128-row TMA boxes + optional 2-CTA Cluster TMA Multicast (CLUSTER=2) halving W L2 BW.
// - Warp-leader empty mbarrier arrivals (8 per CTA) & branchless stage/phase ring.
// - Persistent register/SMEM-accumulated Fused Local Greedy Argmax (zero per-tile HBM
// writes or fences; single coalesced final reduction over <= 132 CTAs at kernel exit).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace keel_deepseek_v41::lm_head::wgmma {

inline constexpr int kK = 5120;
inline constexpr int kBK = 64;
inline constexpr int kKTiles = kK / kBK;  // 80
inline constexpr int kThreads = 384;
inline constexpr int kProducerThreads = 128;
inline constexpr int kConsumerThreads = 256;
inline constexpr int kConsumerWarps = kConsumerThreads / 32;  // 8

// ------------------------------------------------------------------ Ordered key

__device__ __forceinline__ std::uint32_t ordered_score(std::uint32_t bits) {
    const bool is_nan = (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0;
    if (is_nan) return 0xffffffffu;
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float decode_ordered_score(std::uint32_t ord) {
    if (ord == 0xffffffffu) return CUDART_NAN_F;
    const std::uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
    return __uint_as_float(bits);
}

__device__ __forceinline__ std::uint64_t make_key(float val, std::uint32_t token) {
    return (static_cast<std::uint64_t>(ordered_score(__float_as_uint(val))) << 32) |
           static_cast<std::uint32_t>(~token);
}

__device__ __forceinline__ std::uint32_t key_token(std::uint64_t key) {
    return ~static_cast<std::uint32_t>(key);
}

__device__ __forceinline__ float key_val(std::uint64_t key) {
    return decode_ordered_score(static_cast<std::uint32_t>(key >> 32));
}

__device__ __forceinline__ std::uint64_t key_max(std::uint64_t a, std::uint64_t b) {
    return a > b ? a : b;
}

// ------------------------------------------------------------------ SM90a PTX helpers

__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ std::uint32_t cluster_ctarank() {
    std::uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_trigger() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <int RegCount>
__device__ __forceinline__ void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(RegCount));
}

template <int RegCount>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(RegCount));
}

__device__ __forceinline__ void mbarrier_init(std::uint64_t* bar, std::uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(std::uint64_t* bar, std::uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(std::uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_cluster(std::uint64_t* bar, std::uint32_t peer_rank) {
    std::uint32_t dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(bar)), "r"(peer_rank));
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(dst) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(std::uint64_t* bar, std::uint32_t parity) {
    const std::uint32_t addr = smem_u32(bar);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "WAIT_LOOP%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra WAIT_LOOP%=;\n"
        "}\n"
        :: "r"(addr), "r"(parity) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* dst_smem, const CUtensorMap* map, int c0, int c1, std::uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_u32(dst_smem)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar))
        : "memory");
}

__device__ __forceinline__ void tma_load_2d_multicast(
    void* dst_smem, const CUtensorMap* map, int c0, int c1, std::uint64_t* bar, std::uint16_t cta_mask) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster "
        "[%0], [%1, {%2, %3}], [%4], %5;"
        :: "r"(smem_u32(dst_smem)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)), "h"(cta_mask)
        : "memory");
}

__device__ __forceinline__ std::uint64_t make_wgmma_desc_128b(const void* tile) {
    const std::uint64_t start = (smem_u32(tile) & 0x3ffffu) >> 4;
    return start | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void store_f32x2_cs(float* dst, float a, float b) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" :: "l"(dst), "f"(a), "f"(b) : "memory");
}

__device__ __forceinline__ void store_f32x2_wb(float* dst, float a, float b) {
    asm volatile("st.global.wb.v2.f32 [%0], {%1, %2};" :: "l"(dst), "f"(a), "f"(b) : "memory");
}

__device__ __forceinline__ void store_f32x2(float* dst, float a, float b, bool keep_l2) {
    if (keep_l2) {
        store_f32x2_wb(dst, a, b);
    } else {
        store_f32x2_cs(dst, a, b);
    }
}

__device__ __forceinline__ void store_f32x4_cs(float* dst, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void store_f32x4_wb(float* dst, float4 v) {
    asm volatile("st.global.wb.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void store_f32x4(float* dst, float4 v, bool keep_l2) {
    if (keep_l2) {
        store_f32x4_wb(dst, v);
    } else {
        store_f32x4_cs(dst, v);
    }
}

__device__ __forceinline__ float finite_max_acc(float acc_max, float v) {
    return isfinite(v) ? fmaxf(acc_max, v) : acc_max;
}

// ------------------------------------------------------------------ SS-WGMMA BF16 -> FP32

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n32k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "%16, %17, %18, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n40k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
        "%20, %21, %22, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n64k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, %34, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n80k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39}, "
        "%40, %41, %42, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
          "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]),
          "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n128k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%64, %65, %66, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
          "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]),
          "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
          "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]),
          "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]),
          "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]),
          "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]),
          "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]),
          "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n160k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, "
        "%80, %81, %82, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
          "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]),
          "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
          "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]),
          "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]),
          "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]),
          "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]),
          "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]),
          "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63]),
          "+f"(c[64]), "+f"(c[65]), "+f"(c[66]), "+f"(c[67]),
          "+f"(c[68]), "+f"(c[69]), "+f"(c[70]), "+f"(c[71]),
          "+f"(c[72]), "+f"(c[73]), "+f"(c[74]), "+f"(c[75]),
          "+f"(c[76]), "+f"(c[77]), "+f"(c[78]), "+f"(c[79])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n192k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, "
        "%96, %97, %98, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
          "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]),
          "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
          "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]),
          "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]),
          "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]),
          "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]),
          "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]),
          "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63]),
          "+f"(c[64]), "+f"(c[65]), "+f"(c[66]), "+f"(c[67]),
          "+f"(c[68]), "+f"(c[69]), "+f"(c[70]), "+f"(c[71]),
          "+f"(c[72]), "+f"(c[73]), "+f"(c[74]), "+f"(c[75]),
          "+f"(c[76]), "+f"(c[77]), "+f"(c[78]), "+f"(c[79]),
          "+f"(c[80]), "+f"(c[81]), "+f"(c[82]), "+f"(c[83]),
          "+f"(c[84]), "+f"(c[85]), "+f"(c[86]), "+f"(c[87]),
          "+f"(c[88]), "+f"(c[89]), "+f"(c[90]), "+f"(c[91]),
          "+f"(c[92]), "+f"(c[93]), "+f"(c[94]), "+f"(c[95])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n256k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
        "%128, %129, %130, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
          "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]),
          "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
          "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]),
          "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]),
          "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]),
          "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]),
          "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]),
          "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63]),
          "+f"(c[64]), "+f"(c[65]), "+f"(c[66]), "+f"(c[67]),
          "+f"(c[68]), "+f"(c[69]), "+f"(c[70]), "+f"(c[71]),
          "+f"(c[72]), "+f"(c[73]), "+f"(c[74]), "+f"(c[75]),
          "+f"(c[76]), "+f"(c[77]), "+f"(c[78]), "+f"(c[79]),
          "+f"(c[80]), "+f"(c[81]), "+f"(c[82]), "+f"(c[83]),
          "+f"(c[84]), "+f"(c[85]), "+f"(c[86]), "+f"(c[87]),
          "+f"(c[88]), "+f"(c[89]), "+f"(c[90]), "+f"(c[91]),
          "+f"(c[92]), "+f"(c[93]), "+f"(c[94]), "+f"(c[95]),
          "+f"(c[96]), "+f"(c[97]), "+f"(c[98]), "+f"(c[99]),
          "+f"(c[100]), "+f"(c[101]), "+f"(c[102]), "+f"(c[103]),
          "+f"(c[104]), "+f"(c[105]), "+f"(c[106]), "+f"(c[107]),
          "+f"(c[108]), "+f"(c[109]), "+f"(c[110]), "+f"(c[111]),
          "+f"(c[112]), "+f"(c[113]), "+f"(c[114]), "+f"(c[115]),
          "+f"(c[116]), "+f"(c[117]), "+f"(c[118]), "+f"(c[119]),
          "+f"(c[120]), "+f"(c[121]), "+f"(c[122]), "+f"(c[123]),
          "+f"(c[124]), "+f"(c[125]), "+f"(c[126]), "+f"(c[127])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int BN, int SCALE_D>
__device__ __forceinline__ void wgmma_ss_desc(std::uint64_t da, std::uint64_t db, float* acc) {
    if constexpr (BN == 32) {
        wgmma_ss_m64n32k16<SCALE_D>(da, db, acc);
    } else if constexpr (BN == 40) {
        wgmma_ss_m64n40k16<SCALE_D>(da, db, acc);
    } else if constexpr (BN == 64) {
        wgmma_ss_m64n64k16<SCALE_D>(da, db, acc);
    } else if constexpr (BN == 80) {
        wgmma_ss_m64n80k16<SCALE_D>(da, db, acc);
    } else if constexpr (BN == 128) {
        wgmma_ss_m64n128k16<SCALE_D>(da, db, acc);
    } else if constexpr (BN == 160) {
        wgmma_ss_m64n160k16<SCALE_D>(da, db, acc);
    } else if constexpr (BN == 192) {
        wgmma_ss_m64n192k16<SCALE_D>(da, db, acc);
    } else if constexpr (BN == 256) {
        wgmma_ss_m64n256k16<SCALE_D>(da, db, acc);
    }
}

// ------------------------------------------------------------------ Shared Memory sizing

constexpr int kSwapEpiStride = 68;
constexpr int kMaxTopK = 64;
constexpr float kLog2e = 1.4426950408889634f;

struct TokMeta {
    std::int32_t orig_t;    // original row index in [0, T)
    std::int32_t g_idx;     // >= 0 iff grammar_bitmask is active for this row; -1 otherwise
    std::int32_t dban[4];   // 4 dynamic banned global token IDs (-1 = unused)
};

template <int BN>
constexpr int swap_epi_chunk_t() {
    return 32;
}

template <int BN, int STAGES, bool SWAP_AB, bool FUSE_ARGMAX>
constexpr int wgmma_smem_bytes() {
    constexpr int kAStage = 128 * kBK * 2;
    constexpr int kBStage = BN * kBK * 2;
    constexpr int kStageBytes = kAStage + kBStage;
    constexpr int kPipeBytes = STAGES * kStageBytes;
    constexpr int kChunkT = swap_epi_chunk_t<BN>();
    // FUSE_ARGMAX Swap-AB: 8*BN warp scratch + BN primary + BN TokMeta.
    // FUSE_ARGMAX Normal-AB: 128 TokMeta (3 KiB).
    constexpr int kEpiBytes =
        (SWAP_AB && !FUSE_ARGMAX)
            ? (2 * kChunkT * kSwapEpiStride * static_cast<int>(sizeof(float)))
            : (FUSE_ARGMAX
                   ? (SWAP_AB
                          ? (9 * BN * static_cast<int>(sizeof(std::uint64_t)) +
                             BN * static_cast<int>(sizeof(TokMeta)))
                          : (128 * static_cast<int>(sizeof(TokMeta))))
                   : 0);
    constexpr int kBarBytes = 1024;
    return ((kPipeBytes + 1023) & ~1023) + ((kEpiBytes + 1023) & ~1023) + kBarBytes;
}

template <int STAGES>
constexpr int wgmma_topk_lse_smem_bytes() {
    constexpr int kAStage = 128 * kBK * 2;
    constexpr int kBStage = 128 * kBK * 2;
    constexpr int kPipeBytes = STAGES * (kAStage + kBStage);
    // 128 rows * 64 uint64 keys = 64 KiB + 128 TokMeta = 3 KiB
    constexpr int kEpiBytes =
        128 * kMaxTopK * static_cast<int>(sizeof(std::uint64_t)) +
        128 * static_cast<int>(sizeof(TokMeta));
    constexpr int kBarBytes = 1024;
    return ((kPipeBytes + 1023) & ~1023) + ((kEpiBytes + 1023) & ~1023) + kBarBytes;
}

// ------------------------------------------------------------------ Kernel Params & Helpers

struct WgmmaParams {
    float* logits;                    // [T, W] FP32 (null when FUSE_ARGMAX=true)
    std::uint64_t logits_stride;
    float* out_vals;                  // [T] FP32 (or [T, K] for FUSE_TOPK_LSE)
    std::int32_t* out_ids;            // [T] int32 (or [T, K] for FUSE_TOPK_LSE)
    std::uint64_t* argmax_partials;   // [T, partials_stride]
    std::uint32_t* argmax_counters;   // [max_groups] self-resetting
    int argmax_partials_stride;
    int T;
    int W;
    int vocab_begin;
    int total_vocab;
    const std::uint32_t* banned_bitmask;
    int banned_is_global;
    int banned_words;
    // Per-row grammar / dynamic ban / forced-row skip & compaction (all optional / nullptr = off).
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
    const std::int32_t* active_row_map;    // [<= T] compacted row c -> original row orig_t
    const std::int32_t* active_row_count;  // [1] compacted active row count in [0, T]
    // Optional full-logits epilogue hints: L2 cache retention (.wb) and per-row finite max ordered key.
    int keep_l2;
    std::uint32_t* local_row_max_ord; // [T] uint32 ordered_score of max finite local logit (0 = none)
    // FUSE_TOPK_LSE extra fields (unused by standard WGMMA kernels).
    int top_k;
    float* out_lse_max;
    float* out_lse_sum;
    std::uint64_t* topk_partials;     // [T * partials_stride * top_k]
    float2* lse_partials;             // [T * partials_stride]
};

__device__ __forceinline__ std::int32_t ld_global_i32_coherent(const std::int32_t* addr) {
    std::int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ std::uint8_t ld_global_u8_coherent(const std::uint8_t* addr) {
    std::uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return static_cast<std::uint8_t>(v);
}

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

enum RowForceState : int {
    kRowActive = 0,
    kRowForced = 1,
    kRowPaddingSkip = 2,
};

__device__ __forceinline__ bool is_static_banned_local(
    const std::uint32_t* banned_bitmask,
    int banned_is_global,
    int banned_words,
    int vocab_begin,
    int local_v) {
    if (banned_bitmask == nullptr) return false;
    const int bit = (banned_is_global != 0) ? (vocab_begin + local_v) : local_v;
    const int w_idx = bit >> 5;
    if (w_idx < 0 || w_idx >= banned_words) return false;
    return (((__ldg(banned_bitmask + w_idx) >> (bit & 31)) & 1u) != 0u);
}

__device__ __forceinline__ std::uint32_t load_static_banned_word32(
    const std::uint32_t* banned_bitmask,
    int banned_is_global,
    int banned_words,
    int vocab_begin,
    int v_blk) {
    if (banned_bitmask == nullptr) return 0u;
    const int base = (banned_is_global != 0) ? (vocab_begin + v_blk) : v_blk;
    const int w_idx = base >> 5;
    const int rem = base & 31;
    const std::uint32_t lo = (w_idx >= 0 && w_idx < banned_words) ? __ldg(banned_bitmask + w_idx) : 0u;
    if (rem == 0) return lo;
    const std::uint32_t hi = (w_idx + 1 >= 0 && w_idx + 1 < banned_words) ? __ldg(banned_bitmask + w_idx + 1) : 0u;
    return __funnelshift_r(lo, hi, rem);
}

__device__ __forceinline__ int classify_forced_row(
    int orig_t,
    int total_vocab,
    int vocab_begin,
    int W,
    const std::uint32_t* banned_bitmask,
    int banned_is_global,
    int banned_words,
    const std::int32_t* forced_tokens,
    int forced_tokens_capacity,
    const std::uint8_t* grammar_active,
    int grammar_active_capacity,
    int bitmask_per_row,
    const std::int32_t* row_requests,
    const std::int32_t* dynamic_banned_tokens,
    int dynamic_banned_capacity,
    bool all_forced_hint,
    std::int32_t& out_ftok) {
    out_ftok = -1;
    if (forced_tokens == nullptr) return kRowActive;
    const int req = (row_requests != nullptr) ? ld_global_i32_coherent(row_requests + orig_t) : orig_t;
    const int g_idx = (bitmask_per_row != 0) ? orig_t : req;
    bool row_inactive = false;
    if (g_idx < 0) {
        row_inactive = true;
    } else if (grammar_active != nullptr) {
        row_inactive = (grammar_active_capacity > 0 && g_idx >= grammar_active_capacity) ||
                       (ld_global_u8_coherent(grammar_active + g_idx) == 0u);
    } else if (row_requests != nullptr && req < 0) {
        row_inactive = true;
    }
    if (row_inactive) {
        return all_forced_hint ? kRowPaddingSkip : kRowActive;
    }
    if (forced_tokens_capacity > 0 && g_idx >= forced_tokens_capacity) return kRowActive;
    const std::int32_t ftok = ld_global_i32_coherent(forced_tokens + g_idx);
    if (ftok < 0 || ftok >= total_vocab) return kRowActive;
    if (banned_bitmask != nullptr) {
        if (banned_is_global != 0) {
            const int w_idx = ftok >> 5;
            if (w_idx < 0 || w_idx >= banned_words ||
                (((__ldg(banned_bitmask + w_idx) >> (ftok & 31)) & 1u) != 0u)) {
                return kRowActive;
            }
        } else if (ftok >= vocab_begin && ftok < vocab_begin + W) {
            const int local_v = ftok - vocab_begin;
            if (((__ldg(banned_bitmask + (local_v >> 5)) >> (local_v & 31)) & 1u) != 0u) {
                return kRowActive;
            }
        } else {
            // Legacy local-only banned_bitmask covers only this shard; non-owner ranks
            // conservatively project so a statically banned forced token is never skipped.
            return kRowActive;
        }
    }
    if (dynamic_banned_tokens != nullptr && req >= 0 &&
        (dynamic_banned_capacity <= 0 || req < dynamic_banned_capacity)) {
        const std::int32_t* dban = dynamic_banned_tokens + static_cast<std::size_t>(req) * 4;
        if (ftok == ld_global_i32_coherent(dban + 0) || ftok == ld_global_i32_coherent(dban + 1) ||
            ftok == ld_global_i32_coherent(dban + 2) || ftok == ld_global_i32_coherent(dban + 3)) {
            return kRowActive;
        }
    }
    out_ftok = ftok;
    return kRowForced;
}

__device__ __forceinline__ TokMeta load_tok_meta(const WgmmaParams& p, int comp_row) {
    TokMeta m{comp_row, -1, {-1, -1, -1, -1}};
    const int orig_t = (p.active_row_map != nullptr) ? ld_global_i32_coherent(p.active_row_map + comp_row) : comp_row;
    m.orig_t = orig_t;
    const int req = (p.row_requests != nullptr) ? ld_global_i32_coherent(p.row_requests + orig_t) : orig_t;
    const int g_idx = (p.bitmask_per_row != 0) ? orig_t : req;
    if (p.dynamic_banned_tokens != nullptr && req >= 0 && req < p.dynamic_banned_capacity) {
        const std::int32_t* dban = p.dynamic_banned_tokens + static_cast<std::size_t>(req) * 4;
        m.dban[0] = ld_global_i32_coherent(dban + 0);
        m.dban[1] = ld_global_i32_coherent(dban + 1);
        m.dban[2] = ld_global_i32_coherent(dban + 2);
        m.dban[3] = ld_global_i32_coherent(dban + 3);
    }
    if (p.grammar_bitmask != nullptr && g_idx >= 0 && g_idx < p.grammar_capacity) {
        bool gram_on = true;
        if (p.grammar_active != nullptr) {
            gram_on = (g_idx < p.grammar_active_capacity && ld_global_u8_coherent(p.grammar_active + g_idx) != 0u);
        }
        if (gram_on) m.g_idx = g_idx;
    }
    return m;
}

__device__ __forceinline__ std::uint32_t load_gram_word_coherent(
    const std::int32_t* grammar_bitmask,
    int grammar_stride_words,
    int g_idx,
    int w_idx) {
    if (w_idx < 0 || w_idx >= grammar_stride_words) return 0u;
    const std::int32_t* g_row = grammar_bitmask + static_cast<std::size_t>(g_idx) * grammar_stride_words;
    return static_cast<std::uint32_t>(ld_global_i32_coherent(g_row + w_idx));
}

__device__ __forceinline__ bool is_dyn_banned(const TokMeta& m, int gid) {
    return (gid == m.dban[0] || gid == m.dban[1] || gid == m.dban[2] || gid == m.dban[3]);
}

__device__ __forceinline__ void emit_forced_argmax(
    float* out_vals, std::int32_t* out_ids, int row, std::int32_t ftok, int vocab_begin, int W) {
    if (ftok >= vocab_begin && ftok < vocab_begin + W) {
        out_vals[row] = FLT_MAX;
        out_ids[row] = ftok;
    } else {
        out_vals[row] = -CUDART_INF_F;
        out_ids[row] = -1;
    }
}

__device__ __forceinline__ void emit_empty_topk_lse(
    float* out_vals, std::int32_t* out_ids, float* out_lse_max, float* out_lse_sum,
    int row, int top_k) {
    float* v_row = out_vals + static_cast<std::size_t>(row) * top_k;
    std::int32_t* i_row = out_ids + static_cast<std::size_t>(row) * top_k;
    for (int k = 0; k < top_k; ++k) {
        v_row[k] = -CUDART_INF_F;
        i_row[k] = -1;
    }
    out_lse_max[row] = -CUDART_INF_F;
    out_lse_sum[row] = 0.0f;
}

__device__ __forceinline__ void emit_forced_topk_lse(
    float* out_vals, std::int32_t* out_ids, float* out_lse_max, float* out_lse_sum,
    int row, int top_k, std::int32_t ftok, int vocab_begin, int W) {
    const bool owns = (ftok >= vocab_begin && ftok < vocab_begin + W);
    float* v_row = out_vals + static_cast<std::size_t>(row) * top_k;
    std::int32_t* i_row = out_ids + static_cast<std::size_t>(row) * top_k;
    v_row[0] = owns ? FLT_MAX : -CUDART_INF_F;
    i_row[0] = owns ? ftok : -1;
    for (int k = 1; k < top_k; ++k) {
        v_row[k] = -CUDART_INF_F;
        i_row[k] = -1;
    }
    out_lse_max[row] = owns ? FLT_MAX : -CUDART_INF_F;
    out_lse_sum[row] = owns ? 1.0f : 0.0f;
}

// ------------------------------------------------------------------ Unified Persistent Kernel
// CLUSTER in {1, 2}. When CLUSTER == 2:
// - Normal-AB: 2 CTAs in a cluster process (m_pair*2 + 0, m_pair*2 + 1) sharing W (B) via TMA multicast!
// - Swap-AB : 2 CTAs in a cluster process (n_pair*2 + 0, n_pair*2 + 1) sharing W (A) via TMA multicast!

template <int BN, int STAGES, bool SWAP_AB, bool FUSE_ARGMAX, int CLUSTER = 1>
__global__ void __launch_bounds__(kThreads, 1) lm_head_wgmma_persistent_kernel(
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b,
    const __grid_constant__ WgmmaParams p) {
    static_assert(BN == 32 || BN == 40 || BN == 64 || BN == 80 || BN == 128 || BN == 160 || BN == 192 || BN == 256);
    static_assert(!SWAP_AB || BN <= 192);
    static_assert(SWAP_AB || (BN == 128 || BN == 256));
    static_assert(STAGES >= 3 && STAGES <= 8);
    static_assert(CLUSTER == 1 || CLUSTER == 2);

    constexpr int kBM = 128;
    constexpr int kSwapEpiChunkT = swap_epi_chunk_t<BN>();
    constexpr int kAStageBytes = kBM * kBK * 2;  // 16384 B
    constexpr int kBStageBytes = BN * kBK * 2;
    constexpr int kStageBytes = kAStageBytes + kBStageBytes;
    constexpr int kPipeBytes = (STAGES * kStageBytes + 1023) & ~1023;
    constexpr int kEpiBytes =
        (SWAP_AB && !FUSE_ARGMAX)
            ? ((2 * kSwapEpiChunkT * kSwapEpiStride * static_cast<int>(sizeof(float)) + 1023) & ~1023)
            : (FUSE_ARGMAX
                   ? (SWAP_AB
                          ? (((9 * BN * static_cast<int>(sizeof(std::uint64_t)) +
                               BN * static_cast<int>(sizeof(TokMeta))) + 1023) & ~1023)
                          : (((128 * static_cast<int>(sizeof(TokMeta))) + 1023) & ~1023))
                   : 0);

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    __shared__ std::uint32_t s_is_last;
    std::uint8_t* pipe_base = smem_raw;
    std::uint8_t* epi_base = smem_raw + kPipeBytes;
    std::uint64_t* bars = reinterpret_cast<std::uint64_t*>(epi_base + kEpiBytes);
    std::uint64_t* full_bar = bars;
    std::uint64_t* empty_bar = bars + STAGES;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const std::uint32_t c_rank = (CLUSTER == 2) ? cluster_ctarank() : 0u;

    const bool dynamic_ctrl = (p.any_unforced_row_dev != nullptr || p.active_row_count != nullptr);
    int eff_T = p.T;
    if (dynamic_ctrl) {
        // Wait for predecessor BEFORE touching barriers/TMA so all-forced exits return quickly.
        pdl_wait();
        if (p.active_row_count != nullptr) {
            // build_active_row_map_pdl_kernel already validated every row's forced token
            // (bounds + grammar_active + static/dynamic bans) and wrote exact unforced count.
            eff_T = ld_global_i32_coherent(p.active_row_count);
            if (eff_T <= 0) {
                pdl_trigger();
                return;
            }
            if (eff_T > p.T) eff_T = p.T;
        } else if (p.any_unforced_row_dev != nullptr && ld_global_i32_coherent(p.any_unforced_row_dev) == 0) {
            if (p.forced_tokens == nullptr) {
                pdl_trigger();
                return;
            }
            __shared__ std::uint32_t s_any_invalid;
            if (tid == 0) s_any_invalid = 0u;
            __syncthreads();
            for (int t = tid; t < p.T; t += kThreads) {
                std::int32_t ftok = -1;
                const int state = classify_forced_row(
                    t, p.total_vocab, p.vocab_begin, p.W,
                    p.banned_bitmask, p.banned_is_global, p.banned_words,
                    p.forced_tokens, p.forced_tokens_capacity,
                    p.grammar_active, p.grammar_active_capacity,
                    p.bitmask_per_row, p.row_requests,
                    p.dynamic_banned_tokens, p.dynamic_banned_capacity,
                    true, ftok);
                if (state == kRowActive) atomicOr(&s_any_invalid, 1u);
            }
            __syncthreads();
            if (s_any_invalid == 0u) {
                if constexpr (FUSE_ARGMAX) {
                    if (blockIdx.x == 0) {
                        for (int t = tid; t < p.T; t += kThreads) {
                            std::int32_t ftok = -1;
                            const int state = classify_forced_row(
                                t, p.total_vocab, p.vocab_begin, p.W,
                                p.banned_bitmask, p.banned_is_global, p.banned_words,
                                p.forced_tokens, p.forced_tokens_capacity,
                                p.grammar_active, p.grammar_active_capacity,
                                p.bitmask_per_row, p.row_requests,
                                p.dynamic_banned_tokens, p.dynamic_banned_capacity,
                                true, ftok);
                            if (state == kRowForced) {
                                emit_forced_argmax(p.out_vals, p.out_ids, t, ftok, p.vocab_begin, p.W);
                            } else {
                                p.out_vals[t] = -CUDART_INF_F;
                                p.out_ids[t] = -1;
                            }
                        }
                        __syncthreads();
                    }
                }
                pdl_trigger();
                return;
            }
        }
    }

    const int M_max = SWAP_AB ? p.W : p.T;
    const int N_max = SWAP_AB ? p.T : p.W;
    const int num_m_tiles_max = (M_max + kBM - 1) / kBM;
    const int num_n_tiles_max = (N_max + BN - 1) / BN;

    const int M = SWAP_AB ? p.W : eff_T;
    const int N = SWAP_AB ? eff_T : p.W;
    const int num_m_tiles = (M + kBM - 1) / kBM;
    const int num_n_tiles = (N + BN - 1) / BN;
    const int grid_ctas = static_cast<int>(gridDim.x);

    // Tile iteration parameters:
    // - Full-logit CLUSTER=1: flat persistent tiles over eff_T, W-shared dim slowest.
    // - Full-logit CLUSTER=2: cluster iterates pairs over eff_T sharing W via TMA multicast.
    // - FUSE_ARGMAX: each CTA keeps host group assignment (preserving ctas_per_group & partials_stride);
    //   dead groups with my_group >= eff_groups exit immediately BEFORE mbarrier_init!
    int my_group = 0;
    int my_group_rank = 0;
    int ctas_per_group = 1;
    int num_w_tiles = 0;
    int total_work_items = 0;
    int work_start = 0;
    int work_step = 1;

    if constexpr (FUSE_ARGMAX) {
        const int eff_groups = SWAP_AB ? num_n_tiles : num_m_tiles;
        if constexpr (CLUSTER == 2) {
            const int num_clusters = grid_ctas >> 1;
            const int cluster_id = static_cast<int>(blockIdx.x) >> 1;
            const int max_pairs = (SWAP_AB ? num_n_tiles_max : num_m_tiles_max) >> 1;
            const int eff_pairs = (eff_groups + 1) >> 1;
            ctas_per_group = num_clusters / max_pairs;
            const int my_pair = cluster_id % max_pairs;
            if (my_pair >= eff_pairs) {
                if (!dynamic_ctrl) pdl_wait();
                pdl_trigger();
                return;
            }
            my_group_rank = cluster_id / max_pairs;
            my_group = my_pair * 2 + static_cast<int>(c_rank);
            num_w_tiles = SWAP_AB ? num_m_tiles : num_n_tiles;
        } else {
            const int max_groups = SWAP_AB ? num_n_tiles_max : num_m_tiles_max;
            ctas_per_group = grid_ctas / max_groups;
            my_group = static_cast<int>(blockIdx.x) % max_groups;
            if (my_group >= eff_groups) {
                if (!dynamic_ctrl) pdl_wait();
                pdl_trigger();
                return;
            }
            my_group_rank = static_cast<int>(blockIdx.x) / max_groups;
            num_w_tiles = SWAP_AB ? num_m_tiles : num_n_tiles;
        }
        work_start = my_group_rank;
        work_step = ctas_per_group;
        total_work_items = num_w_tiles;
    } else if constexpr (CLUSTER == 2) {
        const int num_clusters = grid_ctas >> 1;
        const int cluster_id = static_cast<int>(blockIdx.x) >> 1;
        if constexpr (!SWAP_AB) {
            const int m_pairs = (num_m_tiles + 1) >> 1;
            total_work_items = m_pairs * num_n_tiles;
            work_start = cluster_id;
            work_step = num_clusters;
        } else {
            const int n_pairs = (num_n_tiles + 1) >> 1;
            total_work_items = num_m_tiles * n_pairs;
            work_start = cluster_id;
            work_step = num_clusters;
        }
    } else {
        total_work_items = num_m_tiles * num_n_tiles;
        work_start = static_cast<int>(blockIdx.x);
        work_step = grid_ctas;
    }

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&full_bar[s], 1u);
            mbarrier_init(&empty_bar[s], static_cast<std::uint32_t>(CLUSTER * kConsumerWarps));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if constexpr (CLUSTER == 2) {
        cluster_sync();
    } else {
        __syncthreads();
    }

    if (!dynamic_ctrl) {
        pdl_wait();
    }
    if constexpr (!FUSE_ARGMAX && CLUSTER == 1) {
        pdl_trigger();
    }

    auto decode_work = [&](int idx, int& m_tile, int& n_tile) {
        if constexpr (FUSE_ARGMAX) {
            if constexpr (!SWAP_AB) {
                m_tile = my_group;
                n_tile = idx;
            } else {
                m_tile = idx;
                n_tile = my_group;
            }
        } else if constexpr (CLUSTER == 2) {
            if constexpr (!SWAP_AB) {
                const int m_pairs = (num_m_tiles + 1) >> 1;
                const int mp = idx % m_pairs;
                n_tile = idx / m_pairs;
                m_tile = mp * 2 + static_cast<int>(c_rank);
            } else {
                const int n_pairs = (num_n_tiles + 1) >> 1;
                const int np = idx % n_pairs;
                m_tile = idx / n_pairs;
                n_tile = np * 2 + static_cast<int>(c_rank);
            }
        } else {
            if constexpr (SWAP_AB) {
                n_tile = idx % num_n_tiles;
                m_tile = idx / num_n_tiles;
            } else {
                m_tile = idx % num_m_tiles;
                n_tile = idx / num_m_tiles;
            }
        }
    };

    if (wg == 0) {
        // ---- Producer warpgroup ----
        warpgroup_reg_dealloc<40>();
        if (tid == 0) {
            int stage = 0;
            std::uint32_t empty_phase = 0;
            bool wrapped = false;

            for (int w_idx = work_start; w_idx < total_work_items; w_idx += work_step) {
                int m_tile, n_tile;
                decode_work(w_idx, m_tile, n_tile);
                const int m0 = m_tile * kBM;
                const int n0 = n_tile * BN;

                for (int kt = 0; kt < kKTiles; ++kt) {
                    if (wrapped) {
                        mbarrier_wait_parity(&empty_bar[stage], empty_phase);
                    }
                    std::uint8_t* a_dst = pipe_base + stage * kStageBytes;
                    std::uint8_t* b_dst = a_dst + kAStageBytes;
                    const int k0 = kt * kBK;

                    mbarrier_arrive_expect_tx(&full_bar[stage], static_cast<std::uint32_t>(kStageBytes));
                    if constexpr (CLUSTER == 2) {
                        if constexpr (!SWAP_AB) {
                            tma_load_2d(a_dst, &map_a, k0, m0, &full_bar[stage]);
                            if (c_rank == 0u) {
                                if constexpr (BN == 256) {
                                    tma_load_2d_multicast(b_dst, &map_b, k0, n0, &full_bar[stage], 0x3u);
                                    tma_load_2d_multicast(b_dst + 16384, &map_b, k0, n0 + 128, &full_bar[stage], 0x3u);
                                } else {
                                    tma_load_2d_multicast(b_dst, &map_b, k0, n0, &full_bar[stage], 0x3u);
                                }
                            }
                        } else {
                            if (c_rank == 0u) {
                                tma_load_2d_multicast(a_dst, &map_a, k0, m0, &full_bar[stage], 0x3u);
                            }
                            tma_load_2d(b_dst, &map_b, k0, n0, &full_bar[stage]);
                        }
                    } else {
                        tma_load_2d(a_dst, &map_a, k0, m0, &full_bar[stage]);
                        if constexpr (BN == 256) {
                            tma_load_2d(b_dst, &map_b, k0, n0, &full_bar[stage]);
                            tma_load_2d(b_dst + 16384, &map_b, k0, n0 + 128, &full_bar[stage]);
                        } else {
                            tma_load_2d(b_dst, &map_b, k0, n0, &full_bar[stage]);
                        }
                    }

                    if (++stage == STAGES) {
                        stage = 0;
                        if (wrapped) empty_phase ^= 1u;
                        wrapped = true;
                    }
                }
            }
        }
    } else {
        // ---- Consumer warpgroups (cwg in {0, 1}) ----
        warpgroup_reg_alloc<232>();
        const int cwg = wg - 1;
        const int wg_tid = tid & 127;
        const int warp = wg_tid >> 5;
        const int lane = wg_tid & 31;
        const int g = lane >> 2;
        const int tl = lane & 3;
        const int r0 = warp * 16 + g;
        const int r1 = r0 + 8;

        const std::uint64_t da_base0 = make_wgmma_desc_128b(pipe_base + cwg * 8192);
        const std::uint64_t db_base0 = make_wgmma_desc_128b(pipe_base + kAStageBytes);
        constexpr std::uint64_t kStageDescStep = static_cast<std::uint64_t>(kStageBytes >> 4);
        std::uint64_t da_cur = da_base0;
        std::uint64_t db_cur = db_base0;

        // Persistent running-best state for FUSE_ARGMAX.
        float run_val0 = -CUDART_INF_F;
        float run_val1 = -CUDART_INF_F;
        int run_id0 = -1;
        int run_id1 = -1;

        const bool has_gram = (p.grammar_bitmask != nullptr);
        const bool has_dban = (p.dynamic_banned_tokens != nullptr);
        const bool has_any_mask = (p.banned_bitmask != nullptr) || has_gram || has_dban;

        std::uint64_t* s_swap_run_best = nullptr;
        TokMeta* s_tok_meta = nullptr;
        if constexpr (FUSE_ARGMAX) {
            const int ctid = cwg * 128 + wg_tid;
            const int group_base = my_group * (SWAP_AB ? BN : kBM);
            if constexpr (SWAP_AB) {
                s_swap_run_best = reinterpret_cast<std::uint64_t*>(epi_base) + 8 * BN;
                s_tok_meta = reinterpret_cast<TokMeta*>(s_swap_run_best + BN);
                if (ctid < BN) {
                    s_swap_run_best[ctid] = 0ull;
                    const int comp_row = group_base + ctid;
                    s_tok_meta[ctid] = (comp_row < eff_T)
                                           ? load_tok_meta(p, comp_row)
                                           : TokMeta{-1, -1, {-1, -1, -1, -1}};
                }
            } else {
                s_tok_meta = reinterpret_cast<TokMeta*>(epi_base);
                if (ctid < kBM) {
                    const int comp_row = group_base + ctid;
                    s_tok_meta[ctid] = (comp_row < eff_T)
                                           ? load_tok_meta(p, comp_row)
                                           : TokMeta{-1, -1, {-1, -1, -1, -1}};
                }
            }
            asm volatile("bar.sync 3, 256;" ::: "memory");
        }

        constexpr int kAccRegs = BN / 2;
        float acc[kAccRegs];

        int stage = 0;
        std::uint32_t full_phase = 0;
        const std::uint32_t peer_rank = c_rank ^ 1u;

        auto release_stage = [&](int rel_stage) {
            if (lane == 0) {
                mbarrier_arrive(&empty_bar[rel_stage]);
                if constexpr (CLUSTER == 2) {
                    mbarrier_arrive_cluster(&empty_bar[rel_stage], peer_rank);
                }
            }
        };

        auto advance_stage = [&]() {
            if (++stage == STAGES) {
                stage = 0;
                full_phase ^= 1u;
                da_cur = da_base0;
                db_cur = db_base0;
            } else {
                da_cur += kStageDescStep;
                db_cur += kStageDescStep;
            }
        };

        for (int w_idx = work_start; w_idx < total_work_items; w_idx += work_step) {
            int m_tile, n_tile;
            decode_work(w_idx, m_tile, n_tile);
            const int m0 = m_tile * kBM;
            const int n0 = n_tile * BN;

            // --- kt = 0 ---
            int prev_stage = stage;
            {
                mbarrier_wait_parity(&full_bar[stage], full_phase);
                const std::uint64_t da0 = da_cur;
                const std::uint64_t db0 = db_cur;
                wgmma_fence();
                wgmma_ss_desc<BN, 0>(da0, db0, acc);
                wgmma_ss_desc<BN, 1>(da0 + 2, db0 + 2, acc);
                wgmma_ss_desc<BN, 1>(da0 + 4, db0 + 4, acc);
                wgmma_ss_desc<BN, 1>(da0 + 6, db0 + 6, acc);
                wgmma_commit();
                advance_stage();
            }

            // --- kt = 1 .. kKTiles - 1 ---
            for (int kt = 1; kt < kKTiles; ++kt) {
                mbarrier_wait_parity(&full_bar[stage], full_phase);
                const std::uint64_t da0 = da_cur;
                const std::uint64_t db0 = db_cur;
                wgmma_fence();
                wgmma_ss_desc<BN, 1>(da0, db0, acc);
                wgmma_ss_desc<BN, 1>(da0 + 2, db0 + 2, acc);
                wgmma_ss_desc<BN, 1>(da0 + 4, db0 + 4, acc);
                wgmma_ss_desc<BN, 1>(da0 + 6, db0 + 6, acc);
                wgmma_commit();

                wgmma_wait<1>();
                release_stage(prev_stage);

                prev_stage = stage;
                advance_stage();
            }

            wgmma_wait<0>();
            release_stage(prev_stage);

            // ======================== PER-TILE EPILOGUE ========================
            if constexpr (!FUSE_ARGMAX) {
                const bool has_sban = (p.banned_bitmask != nullptr);
                const bool keep_l2 = (p.keep_l2 != 0);
                const bool track_row_max = (p.local_row_max_ord != nullptr);
                if constexpr (!SWAP_AB) {
                    const int c0 = m0 + cwg * 64 + r0;
                    const int c1 = m0 + cwg * 64 + r1;
                    const bool ok0 = (c0 < eff_T);
                    const bool ok1 = (c1 < eff_T);
                    const int t0 = (ok0 && p.active_row_map != nullptr)
                                       ? ld_global_i32_coherent(p.active_row_map + c0)
                                       : c0;
                    const int t1 = (ok1 && p.active_row_map != nullptr)
                                       ? ld_global_i32_coherent(p.active_row_map + c1)
                                       : c1;
                    float* row0 = p.logits + static_cast<std::uint64_t>(t0) * p.logits_stride + n0;
                    float* row1 = p.logits + static_cast<std::uint64_t>(t1) * p.logits_stride + n0;
                    float rmax0 = -CUDART_INF_F;
                    float rmax1 = -CUDART_INF_F;

                    if (!has_sban) {
                        if (n0 + BN <= p.W) {
#pragma unroll
                            for (int j = 0; j < BN / 8; ++j) {
                                const int col = j * 8 + tl * 2;
                                const float a0 = acc[j * 4 + 0];
                                const float a1 = acc[j * 4 + 1];
                                const float a2 = acc[j * 4 + 2];
                                const float a3 = acc[j * 4 + 3];
                                if (ok0) {
                                    store_f32x2(row0 + col, a0, a1, keep_l2);
                                    if (track_row_max) {
                                        rmax0 = finite_max_acc(rmax0, a0);
                                        rmax0 = finite_max_acc(rmax0, a1);
                                    }
                                }
                                if (ok1) {
                                    store_f32x2(row1 + col, a2, a3, keep_l2);
                                    if (track_row_max) {
                                        rmax1 = finite_max_acc(rmax1, a2);
                                        rmax1 = finite_max_acc(rmax1, a3);
                                    }
                                }
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < BN / 8; ++j) {
                                const int col = j * 8 + tl * 2;
                                const int v = n0 + col;
                                const float a0 = acc[j * 4 + 0];
                                const float a1 = acc[j * 4 + 1];
                                const float a2 = acc[j * 4 + 2];
                                const float a3 = acc[j * 4 + 3];
                                if (v + 1 < p.W) {
                                    if (ok0) {
                                        store_f32x2(row0 + col, a0, a1, keep_l2);
                                        if (track_row_max) {
                                            rmax0 = finite_max_acc(rmax0, a0);
                                            rmax0 = finite_max_acc(rmax0, a1);
                                        }
                                    }
                                    if (ok1) {
                                        store_f32x2(row1 + col, a2, a3, keep_l2);
                                        if (track_row_max) {
                                            rmax1 = finite_max_acc(rmax1, a2);
                                            rmax1 = finite_max_acc(rmax1, a3);
                                        }
                                    }
                                } else if (v < p.W) {
                                    if (ok0) {
                                        row0[col] = a0;
                                        if (track_row_max) rmax0 = finite_max_acc(rmax0, a0);
                                    }
                                    if (ok1) {
                                        row1[col] = a2;
                                        if (track_row_max) rmax1 = finite_max_acc(rmax1, a2);
                                    }
                                }
                            }
                        }
                    } else {
                        // Fused 4KB static banned_bitmask masking in epilogue (1 L1 word load / 32 vocab cols).
#pragma unroll
                        for (int jg = 0; jg < BN / 32; ++jg) {
                            const int v_blk = n0 + jg * 32;
                            const std::uint32_t sban_w =
                                (v_blk < p.W)
                                    ? load_static_banned_word32(
                                          p.banned_bitmask, p.banned_is_global, p.banned_words, p.vocab_begin, v_blk)
                                    : 0xffffffffu;
#pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                const int j = jg * 4 + jj;
                                const int bit0 = jj * 8 + tl * 2;
                                const int col = jg * 32 + bit0;
                                const int v = n0 + col;
                                const bool b0 = ((sban_w >> bit0) & 1u) != 0u;
                                const bool b1 = ((sban_w >> (bit0 + 1)) & 1u) != 0u;
                                const float o0 = b0 ? -CUDART_INF_F : acc[j * 4 + 0];
                                const float o1 = b1 ? -CUDART_INF_F : acc[j * 4 + 1];
                                const float o2 = b0 ? -CUDART_INF_F : acc[j * 4 + 2];
                                const float o3 = b1 ? -CUDART_INF_F : acc[j * 4 + 3];
                                if (v + 1 < p.W) {
                                    if (ok0) {
                                        store_f32x2(row0 + col, o0, o1, keep_l2);
                                        if (track_row_max) {
                                            rmax0 = finite_max_acc(rmax0, o0);
                                            rmax0 = finite_max_acc(rmax0, o1);
                                        }
                                    }
                                    if (ok1) {
                                        store_f32x2(row1 + col, o2, o3, keep_l2);
                                        if (track_row_max) {
                                            rmax1 = finite_max_acc(rmax1, o2);
                                            rmax1 = finite_max_acc(rmax1, o3);
                                        }
                                    }
                                } else if (v < p.W) {
                                    if (ok0) {
                                        row0[col] = o0;
                                        if (track_row_max) rmax0 = finite_max_acc(rmax0, o0);
                                    }
                                    if (ok1) {
                                        row1[col] = o2;
                                        if (track_row_max) rmax1 = finite_max_acc(rmax1, o2);
                                    }
                                }
                            }
                        }
                    }

                    if (track_row_max) {
                        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
                        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
                        if (tl == 0) {
                            if (ok0 && isfinite(rmax0)) {
                                atomicMax(&p.local_row_max_ord[t0], ordered_score(__float_as_uint(rmax0)));
                            }
                            if (ok1 && isfinite(rmax1)) {
                                atomicMax(&p.local_row_max_ord[t1], ordered_score(__float_as_uint(rmax1)));
                            }
                        }
                    }
                } else {
                    float* wg_epi = reinterpret_cast<float*>(epi_base) + cwg * kSwapEpiChunkT * kSwapEpiStride;
                    const int v_base = m0 + cwg * 64;
                    const bool full_w = (v_base + 64 <= p.W);
                    const bool ban0 = has_sban && (v_base + r0 < p.W) &&
                                      is_static_banned_local(p.banned_bitmask, p.banned_is_global, p.banned_words,
                                                             p.vocab_begin, v_base + r0);
                    const bool ban1 = has_sban && (v_base + r1 < p.W) &&
                                      is_static_banned_local(p.banned_bitmask, p.banned_is_global, p.banned_words,
                                                             p.vocab_begin, v_base + r1);
                    constexpr int kNumEpiChunks = (BN + kSwapEpiChunkT - 1) / kSwapEpiChunkT;

                    auto emit_epi_chunk = [&](auto chunk_ic) {
                        constexpr int chunk = decltype(chunk_ic)::value;
                        constexpr int t_off = chunk * kSwapEpiChunkT;
                        const int t_rem = eff_T - (n0 + t_off);
                        if (t_rem > 0) {
                            const int chunk_t = (t_rem < kSwapEpiChunkT) ? t_rem : kSwapEpiChunkT;
                            constexpr int j_start = t_off >> 3;
                            constexpr int j_end = ((t_off + kSwapEpiChunkT) <= BN)
                                                      ? ((t_off + kSwapEpiChunkT) >> 3)
                                                      : (BN >> 3);

                            if (!has_sban) {
#pragma unroll
                                for (int j = j_start; j < j_end; ++j) {
                                    const int local_t = (j - j_start) * 8 + tl * 2;
                                    wg_epi[local_t * kSwapEpiStride + r0] = acc[j * 4 + 0];
                                    wg_epi[(local_t + 1) * kSwapEpiStride + r0] = acc[j * 4 + 1];
                                    wg_epi[local_t * kSwapEpiStride + r1] = acc[j * 4 + 2];
                                    wg_epi[(local_t + 1) * kSwapEpiStride + r1] = acc[j * 4 + 3];
                                }
                            } else {
#pragma unroll
                                for (int j = j_start; j < j_end; ++j) {
                                    const int local_t = (j - j_start) * 8 + tl * 2;
                                    wg_epi[local_t * kSwapEpiStride + r0] = ban0 ? -CUDART_INF_F : acc[j * 4 + 0];
                                    wg_epi[(local_t + 1) * kSwapEpiStride + r0] = ban0 ? -CUDART_INF_F : acc[j * 4 + 1];
                                    wg_epi[local_t * kSwapEpiStride + r1] = ban1 ? -CUDART_INF_F : acc[j * 4 + 2];
                                    wg_epi[(local_t + 1) * kSwapEpiStride + r1] = ban1 ? -CUDART_INF_F : acc[j * 4 + 3];
                                }
                            }
                            if (cwg == 0) {
                                asm volatile("bar.sync 1, 128;" ::: "memory");
                            } else {
                                asm volatile("bar.sync 2, 128;" ::: "memory");
                            }

                            const int row_sub = wg_tid >> 4;
                            const int vec_col = wg_tid & 15;
                            const unsigned hmask = (wg_tid & 16) ? 0xffff0000u : 0x0000ffffu;
                            for (int lt = row_sub; lt < chunk_t; lt += 8) {
                                const int c_idx = n0 + t_off + lt;
                                const int t_idx = (p.active_row_map != nullptr)
                                                      ? ld_global_i32_coherent(p.active_row_map + c_idx)
                                                      : c_idx;
                                const int v_idx = v_base + vec_col * 4;
                                const float4 fv = *reinterpret_cast<const float4*>(
                                    &wg_epi[lt * kSwapEpiStride + vec_col * 4]);
                                float* dst = p.logits + static_cast<std::uint64_t>(t_idx) * p.logits_stride + v_idx;
                                float rmax = -CUDART_INF_F;
                                if (full_w || v_idx + 3 < p.W) {
                                    store_f32x4(dst, fv, keep_l2);
                                    if (track_row_max) {
                                        rmax = finite_max_acc(rmax, fv.x);
                                        rmax = finite_max_acc(rmax, fv.y);
                                        rmax = finite_max_acc(rmax, fv.z);
                                        rmax = finite_max_acc(rmax, fv.w);
                                    }
                                } else {
                                    if (v_idx + 0 < p.W) {
                                        dst[0] = fv.x;
                                        if (track_row_max) rmax = finite_max_acc(rmax, fv.x);
                                    }
                                    if (v_idx + 1 < p.W) {
                                        dst[1] = fv.y;
                                        if (track_row_max) rmax = finite_max_acc(rmax, fv.y);
                                    }
                                    if (v_idx + 2 < p.W) {
                                        dst[2] = fv.z;
                                        if (track_row_max) rmax = finite_max_acc(rmax, fv.z);
                                    }
                                }
                                if (track_row_max) {
                                    rmax = fmaxf(rmax, __shfl_xor_sync(hmask, rmax, 1));
                                    rmax = fmaxf(rmax, __shfl_xor_sync(hmask, rmax, 2));
                                    rmax = fmaxf(rmax, __shfl_xor_sync(hmask, rmax, 4));
                                    rmax = fmaxf(rmax, __shfl_xor_sync(hmask, rmax, 8));
                                    if (vec_col == 0 && isfinite(rmax)) {
                                        atomicMax(&p.local_row_max_ord[t_idx], ordered_score(__float_as_uint(rmax)));
                                    }
                                }
                            }
                            if (cwg == 0) {
                                asm volatile("bar.sync 1, 128;" ::: "memory");
                            } else {
                                asm volatile("bar.sync 2, 128;" ::: "memory");
                            }
                        }
                    };
                    [&]<int... Cs>(std::integer_sequence<int, Cs...>) {
                        (emit_epi_chunk(std::integral_constant<int, Cs>{}), ...);
                    }(std::make_integer_sequence<int, kNumEpiChunks>{});
                }
            } else {
                // FUSE_ARGMAX: accumulate purely in registers / SMEM (ZERO HBM writes or fences in loop!).
                if constexpr (!SWAP_AB) {
                    const int c0 = m0 + cwg * 64 + r0;
                    const int c1 = m0 + cwg * 64 + r1;
                    const bool ok0 = (c0 < eff_T);
                    const bool ok1 = (c1 < eff_T);
                    auto upd = [](float& bv, int& bi, float v, int id) {
                        if (bi < 0 || (!isnan(bv) && !(v <= bv))) {
                            bv = v;
                            bi = id;
                        }
                    };
                    if (!has_any_mask && n0 + BN <= p.W) {
                        // Branchless finite fast-path: if isfinite(sum), mathematically ZERO NaN/Inf in tile!
                        float sum0 = 0.0f;
                        float sum1 = 0.0f;
#pragma unroll
                        for (int j = 0; j < BN / 8; ++j) {
                            sum0 += (acc[j * 4 + 0] + acc[j * 4 + 1]);
                            sum1 += (acc[j * 4 + 2] + acc[j * 4 + 3]);
                        }
                        if (ok0) {
                            if (isfinite(sum0) && !isnan(run_val0)) {
#pragma unroll
                                for (int j = 0; j < BN / 8; ++j) {
                                    const int g0 = p.vocab_begin + n0 + j * 8 + tl * 2;
                                    const float a0 = acc[j * 4 + 0];
                                    const float a1 = acc[j * 4 + 1];
                                    if (a0 > run_val0) { run_val0 = a0; run_id0 = g0; }
                                    if (a1 > run_val0) { run_val0 = a1; run_id0 = g0 + 1; }
                                }
                            } else {
#pragma unroll
                                for (int j = 0; j < BN / 8; ++j) {
                                    const int g0 = p.vocab_begin + n0 + j * 8 + tl * 2;
                                    upd(run_val0, run_id0, acc[j * 4 + 0], g0);
                                    upd(run_val0, run_id0, acc[j * 4 + 1], g0 + 1);
                                }
                            }
                        }
                        if (ok1) {
                            if (isfinite(sum1) && !isnan(run_val1)) {
#pragma unroll
                                for (int j = 0; j < BN / 8; ++j) {
                                    const int g0 = p.vocab_begin + n0 + j * 8 + tl * 2;
                                    const float a2 = acc[j * 4 + 2];
                                    const float a3 = acc[j * 4 + 3];
                                    if (a2 > run_val1) { run_val1 = a2; run_id1 = g0; }
                                    if (a3 > run_val1) { run_val1 = a3; run_id1 = g0 + 1; }
                                }
                            } else {
#pragma unroll
                                for (int j = 0; j < BN / 8; ++j) {
                                    const int g0 = p.vocab_begin + n0 + j * 8 + tl * 2;
                                    upd(run_val1, run_id1, acc[j * 4 + 2], g0);
                                    upd(run_val1, run_id1, acc[j * 4 + 3], g0 + 1);
                                }
                            }
                        }
                    } else if (!has_gram && !has_dban) {
                        // Static banned_bitmask or partial tail W only.
#pragma unroll
                        for (int jg = 0; jg < BN / 32; ++jg) {
                            const int v_blk = n0 + jg * 32;
                            const std::uint32_t sban_w =
                                (v_blk < p.W)
                                    ? load_static_banned_word32(
                                          p.banned_bitmask, p.banned_is_global, p.banned_words, p.vocab_begin, v_blk)
                                    : 0xffffffffu;
#pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                const int j = jg * 4 + jj;
                                const int bit0 = jj * 8 + tl * 2;
                                const int v = v_blk + bit0;
                                if (v < p.W && (((sban_w >> bit0) & 1u) == 0u)) {
                                    const int gid0 = p.vocab_begin + v;
                                    if (ok0) upd(run_val0, run_id0, acc[j * 4 + 0], gid0);
                                    if (ok1) upd(run_val1, run_id1, acc[j * 4 + 2], gid0);
                                }
                                if (v + 1 < p.W && (((sban_w >> (bit0 + 1)) & 1u) == 0u)) {
                                    const int gid1 = p.vocab_begin + v + 1;
                                    if (ok0) upd(run_val0, run_id0, acc[j * 4 + 1], gid1);
                                    if (ok1) upd(run_val1, run_id1, acc[j * 4 + 3], gid1);
                                }
                            }
                        }
                    } else {
                        // Per-row grammar bitmask + dynamic 4-token ban + static ban (word-level bitmask loads: 1 load / 32 cols!).
                        const TokMeta& meta0 = s_tok_meta[cwg * 64 + r0];
                        const TokMeta& meta1 = s_tok_meta[cwg * 64 + r1];
                        const int gidx0 = has_gram ? meta0.g_idx : -1;
                        const int gidx1 = has_gram ? meta1.g_idx : -1;
                        const std::int32_t* gr0 =
                            (gidx0 >= 0) ? (p.grammar_bitmask + static_cast<std::size_t>(gidx0) * p.grammar_stride_words) : nullptr;
                        const std::int32_t* gr1 =
                            (gidx1 >= 0) ? (p.grammar_bitmask + static_cast<std::size_t>(gidx1) * p.grammar_stride_words) : nullptr;
                        const int bm_base = (p.bitmask_is_sharded != 0) ? 0 : p.vocab_begin;

                        auto upd_masked = [&](bool ok, const TokMeta& meta, bool row_gram,
                                              int gid, bool sban, bool gram_bit, float val,
                                              float& rv, int& ri) {
                            if (!ok || sban) return;
                            if (row_gram && !gram_bit) return;
                            if (has_dban && is_dyn_banned(meta, gid)) return;
                            upd(rv, ri, val, gid);
                        };

                        // Process 32 vocab columns (4 consecutive j steps) per bitmask word load!
#pragma unroll
                        for (int jg = 0; jg < BN / 32; ++jg) {
                            const int v_blk = n0 + jg * 32;
                            const std::uint32_t sban_w =
                                (v_blk < p.W)
                                    ? load_static_banned_word32(
                                          p.banned_bitmask, p.banned_is_global, p.banned_words, p.vocab_begin, v_blk)
                                    : 0xffffffffu;
                            const int g_w_idx = (bm_base + v_blk) >> 5;
                            const bool g_w_ok = (g_w_idx >= 0 && g_w_idx < p.grammar_stride_words);
                            // Note: n0 is multiple of 128 and vocab_begin is multiple of 32 (or if unaligned, handle shift).
                            const int bm_bit_rem = (bm_base + v_blk) & 31;
                            std::uint32_t g0_w = 0xffffffffu;
                            std::uint32_t g1_w = 0xffffffffu;
                            if (gr0 != nullptr) {
                                const std::uint32_t lo = g_w_ok ? static_cast<std::uint32_t>(ld_global_i32_coherent(gr0 + g_w_idx)) : 0u;
                                if (bm_bit_rem == 0) {
                                    g0_w = lo;
                                } else {
                                    const std::uint32_t hi =
                                        (g_w_idx + 1 >= 0 && g_w_idx + 1 < p.grammar_stride_words)
                                            ? static_cast<std::uint32_t>(ld_global_i32_coherent(gr0 + g_w_idx + 1))
                                            : 0u;
                                    g0_w = __funnelshift_r(lo, hi, bm_bit_rem);
                                }
                            }
                            if (gr1 != nullptr) {
                                const std::uint32_t lo = g_w_ok ? static_cast<std::uint32_t>(ld_global_i32_coherent(gr1 + g_w_idx)) : 0u;
                                if (bm_bit_rem == 0) {
                                    g1_w = lo;
                                } else {
                                    const std::uint32_t hi =
                                        (g_w_idx + 1 >= 0 && g_w_idx + 1 < p.grammar_stride_words)
                                            ? static_cast<std::uint32_t>(ld_global_i32_coherent(gr1 + g_w_idx + 1))
                                            : 0u;
                                    g1_w = __funnelshift_r(lo, hi, bm_bit_rem);
                                }
                            }

#pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                const int j = jg * 4 + jj;
                                const int bit0 = jj * 8 + tl * 2;
                                const int v = v_blk + bit0;
                                if (v < p.W) {
                                    const int gid0 = p.vocab_begin + v;
                                    const bool sb0 = ((sban_w >> bit0) & 1u) != 0u;
                                    upd_masked(ok0, meta0, gr0 != nullptr, gid0, sb0, ((g0_w >> bit0) & 1u) != 0u,
                                               acc[j * 4 + 0], run_val0, run_id0);
                                    upd_masked(ok1, meta1, gr1 != nullptr, gid0, sb0, ((g1_w >> bit0) & 1u) != 0u,
                                               acc[j * 4 + 2], run_val1, run_id1);
                                }
                                if (v + 1 < p.W) {
                                    const int gid1 = p.vocab_begin + v + 1;
                                    const bool sb1 = ((sban_w >> (bit0 + 1)) & 1u) != 0u;
                                    upd_masked(ok0, meta0, gr0 != nullptr, gid1, sb1, ((g0_w >> (bit0 + 1)) & 1u) != 0u,
                                               acc[j * 4 + 1], run_val0, run_id0);
                                    upd_masked(ok1, meta1, gr1 != nullptr, gid1, sb1, ((g1_w >> (bit0 + 1)) & 1u) != 0u,
                                               acc[j * 4 + 3], run_val1, run_id1);
                                }
                            }
                        }
                    }
                } else {
                    // Swap-AB FUSE_ARGMAX
                    const int v0 = m0 + cwg * 64 + r0;
                    const int v1 = m0 + cwg * 64 + r1;
                    const bool ok0 = (v0 < p.W);
                    const bool ok1 = (v1 < p.W);
                    const bool sban0 = ok0 && is_static_banned_local(
                        p.banned_bitmask, p.banned_is_global, p.banned_words, p.vocab_begin, v0);
                    const bool sban1 = ok1 && is_static_banned_local(
                        p.banned_bitmask, p.banned_is_global, p.banned_words, p.vocab_begin, v1);
                    const bool v0_unbanned = ok0 && !sban0;
                    const bool v1_unbanned = ok1 && !sban1;
                    const int gid0 = p.vocab_begin + v0;
                    const int gid1 = p.vocab_begin + v1;
                    std::uint64_t* wg_keys = reinterpret_cast<std::uint64_t*>(epi_base) + cwg * 4 * BN;

                    auto best2 = [](float a, int ia, bool oa, float b, int ib, bool ob) -> std::uint64_t {
                        if (!oa && !ob) return 0ull;
                        if (!ob) return make_key(a, static_cast<std::uint32_t>(ia));
                        if (!oa) return make_key(b, static_cast<std::uint32_t>(ib));
                        if (!isnan(a) && !(b <= a)) {
                            return make_key(b, static_cast<std::uint32_t>(ib));
                        }
                        return make_key(a, static_cast<std::uint32_t>(ia));
                    };

                    if (!has_gram && !has_dban) {
#pragma unroll
                        for (int j = 0; j < BN / 8; ++j) {
                            const int col0 = j * 8 + tl * 2;
                            const int col1 = col0 + 1;
                            std::uint64_t k0 = (n0 + col0 < eff_T)
                                                   ? best2(acc[j * 4 + 0], gid0, v0_unbanned, acc[j * 4 + 2], gid1, v1_unbanned)
                                                   : 0ull;
                            std::uint64_t k1 = (n0 + col1 < eff_T)
                                                   ? best2(acc[j * 4 + 1], gid0, v0_unbanned, acc[j * 4 + 3], gid1, v1_unbanned)
                                                   : 0ull;
                            k0 = key_max(k0, __shfl_xor_sync(0xffffffffu, k0, 4));
                            k0 = key_max(k0, __shfl_xor_sync(0xffffffffu, k0, 8));
                            k0 = key_max(k0, __shfl_xor_sync(0xffffffffu, k0, 16));
                            k1 = key_max(k1, __shfl_xor_sync(0xffffffffu, k1, 4));
                            k1 = key_max(k1, __shfl_xor_sync(0xffffffffu, k1, 8));
                            k1 = key_max(k1, __shfl_xor_sync(0xffffffffu, k1, 16));
                            if (g == 0) {
                                wg_keys[warp * BN + col0] = k0;
                                wg_keys[warp * BN + col1] = k1;
                            }
                        }
                        asm volatile("bar.sync 3, 256;" ::: "memory");
                        const int ctid = cwg * 128 + wg_tid;
                        if (ctid < BN && n0 + ctid < eff_T) {
                            std::uint64_t best = s_swap_run_best[ctid];
                            const std::uint64_t* all_keys = reinterpret_cast<const std::uint64_t*>(epi_base);
#pragma unroll
                            for (int w = 0; w < 8; ++w) {
                                best = key_max(best, all_keys[w * BN + ctid]);
                            }
                            s_swap_run_best[ctid] = best;
                        }
                        asm volatile("bar.sync 3, 256;" ::: "memory");
                    } else {
                        // Strict grammar-allowed & unbanned primary keys (1 coherent word load per col when w0_idx == w1_idx).
                        const int bit0 = (p.bitmask_is_sharded != 0) ? v0 : gid0;
                        const int bit1 = (p.bitmask_is_sharded != 0) ? v1 : gid1;
                        const int w0_idx = bit0 >> 5;
                        const int b0_off = bit0 & 31;
                        const int w1_idx = bit1 >> 5;
                        const int b1_off = bit1 & 31;
                        const bool same_word = (w0_idx == w1_idx);
                        const int ctid = cwg * 128 + wg_tid;
#pragma unroll
                        for (int j = 0; j < BN / 8; ++j) {
                            const int col0 = j * 8 + tl * 2;
                            const int col1 = col0 + 1;
                            std::uint64_t k0 = 0ull;
                            std::uint64_t k1 = 0ull;
                            if (n0 + col0 < eff_T) {
                                const TokMeta& m = s_tok_meta[col0];
                                bool g_ok0 = true, g_ok1 = true;
                                if (m.g_idx >= 0) {
                                    const std::uint32_t gw0 = load_gram_word_coherent(p.grammar_bitmask, p.grammar_stride_words, m.g_idx, w0_idx);
                                    const std::uint32_t gw1 = same_word ? gw0 : load_gram_word_coherent(p.grammar_bitmask, p.grammar_stride_words, m.g_idx, w1_idx);
                                    g_ok0 = (((gw0 >> b0_off) & 1u) != 0u);
                                    g_ok1 = (((gw1 >> b1_off) & 1u) != 0u);
                                }
                                const bool allow0 = v0_unbanned && g_ok0 && (!has_dban || !is_dyn_banned(m, gid0));
                                const bool allow1 = v1_unbanned && g_ok1 && (!has_dban || !is_dyn_banned(m, gid1));
                                k0 = best2(acc[j * 4 + 0], gid0, allow0, acc[j * 4 + 2], gid1, allow1);
                            }
                            if (n0 + col1 < eff_T) {
                                const TokMeta& m = s_tok_meta[col1];
                                bool g_ok0 = true, g_ok1 = true;
                                if (m.g_idx >= 0) {
                                    const std::uint32_t gw0 = load_gram_word_coherent(p.grammar_bitmask, p.grammar_stride_words, m.g_idx, w0_idx);
                                    const std::uint32_t gw1 = same_word ? gw0 : load_gram_word_coherent(p.grammar_bitmask, p.grammar_stride_words, m.g_idx, w1_idx);
                                    g_ok0 = (((gw0 >> b0_off) & 1u) != 0u);
                                    g_ok1 = (((gw1 >> b1_off) & 1u) != 0u);
                                }
                                const bool allow0 = v0_unbanned && g_ok0 && (!has_dban || !is_dyn_banned(m, gid0));
                                const bool allow1 = v1_unbanned && g_ok1 && (!has_dban || !is_dyn_banned(m, gid1));
                                k1 = best2(acc[j * 4 + 1], gid0, allow0, acc[j * 4 + 3], gid1, allow1);
                            }
                            k0 = key_max(k0, __shfl_xor_sync(0xffffffffu, k0, 4));
                            k0 = key_max(k0, __shfl_xor_sync(0xffffffffu, k0, 8));
                            k0 = key_max(k0, __shfl_xor_sync(0xffffffffu, k0, 16));
                            k1 = key_max(k1, __shfl_xor_sync(0xffffffffu, k1, 4));
                            k1 = key_max(k1, __shfl_xor_sync(0xffffffffu, k1, 8));
                            k1 = key_max(k1, __shfl_xor_sync(0xffffffffu, k1, 16));
                            if (g == 0) {
                                wg_keys[warp * BN + col0] = k0;
                                wg_keys[warp * BN + col1] = k1;
                            }
                        }
                        asm volatile("bar.sync 3, 256;" ::: "memory");
                        if (ctid < BN && n0 + ctid < eff_T) {
                            std::uint64_t best = s_swap_run_best[ctid];
                            const std::uint64_t* all_keys = reinterpret_cast<const std::uint64_t*>(epi_base);
#pragma unroll
                            for (int w = 0; w < 8; ++w) {
                                best = key_max(best, all_keys[w * BN + ctid]);
                            }
                            s_swap_run_best[ctid] = best;
                        }
                        asm volatile("bar.sync 3, 256;" ::: "memory");
                    }
                }
            }
        }  // end persistent tile loop

        // ======================== ONCE-PER-KERNEL FUSED ARGMAX FINALIZE ========================
        if constexpr (FUSE_ARGMAX) {
            const int ctid = cwg * 128 + wg_tid;
            const int group_base = my_group * (SWAP_AB ? BN : kBM);
            const int group_size = SWAP_AB ? BN : kBM;
            const bool group_has_rows = (group_base < eff_T);

            if (group_has_rows) {
                if constexpr (!SWAP_AB) {
                    std::uint64_t run_best0 = (run_id0 >= 0) ? make_key(run_val0, static_cast<std::uint32_t>(run_id0)) : 0ull;
                    std::uint64_t run_best1 = (run_id1 >= 0) ? make_key(run_val1, static_cast<std::uint32_t>(run_id1)) : 0ull;
                    run_best0 = key_max(run_best0, __shfl_xor_sync(0xffffffffu, run_best0, 1));
                    run_best0 = key_max(run_best0, __shfl_xor_sync(0xffffffffu, run_best0, 2));
                    run_best1 = key_max(run_best1, __shfl_xor_sync(0xffffffffu, run_best1, 1));
                    run_best1 = key_max(run_best1, __shfl_xor_sync(0xffffffffu, run_best1, 2));

                    if (tl == 0) {
                        const int c0 = group_base + cwg * 64 + r0;
                        const int c1 = group_base + cwg * 64 + r1;
                        if (c0 < eff_T) {
                            p.argmax_partials[static_cast<std::size_t>(c0) * p.argmax_partials_stride + my_group_rank] = run_best0;
                        }
                        if (c1 < eff_T) {
                            p.argmax_partials[static_cast<std::size_t>(c1) * p.argmax_partials_stride + my_group_rank] = run_best1;
                        }
                    }
                } else {
                    if (ctid < BN && group_base + ctid < eff_T) {
                        const int c_idx = group_base + ctid;
                        p.argmax_partials[static_cast<std::size_t>(c_idx) * p.argmax_partials_stride + my_group_rank] =
                            s_swap_run_best[ctid];
                    }
                }

                asm volatile("bar.sync 3, 256;" ::: "memory");
                if (ctid == 0) {
                    __threadfence();
                    std::uint32_t old;
                    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                                 : "=r"(old) : "l"(&p.argmax_counters[my_group]) : "memory");
                    s_is_last = (old == static_cast<std::uint32_t>(ctas_per_group - 1)) ? 1u : 0u;
                }
                asm volatile("bar.sync 3, 256;" ::: "memory");
                const bool is_last = (s_is_last != 0u);
                asm volatile("bar.sync 3, 256;" ::: "memory");

                if (is_last) {
                    const int active_n = min(group_size, eff_T - group_base);
                    const int cwarp = ctid >> 5;  // 0..7
                    for (int tok = cwarp; tok < active_n; tok += kConsumerWarps) {
                        const int c_idx = group_base + tok;
                        const int orig_t = s_tok_meta[tok].orig_t;
                        const std::uint64_t* row =
                            p.argmax_partials + static_cast<std::size_t>(c_idx) * p.argmax_partials_stride;
                        std::uint64_t best = 0;
                        for (int r = lane; r < ctas_per_group; r += 32) {
                            std::uint64_t val;
                            asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(val) : "l"(row + r) : "memory");
                            best = key_max(best, val);
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            best = key_max(best, __shfl_xor_sync(0xffffffffu, best, off));
                        }
                        if (lane == 0) {
                            if (best != 0ull) {
                                p.out_vals[orig_t] = key_val(best);
                                p.out_ids[orig_t] = static_cast<std::int32_t>(key_token(best));
                            } else {
                                p.out_vals[orig_t] = -CUDART_INF_F;
                                p.out_ids[orig_t] = -1;
                            }
                        }
                    }
                    if (ctid == 0) {
                        p.argmax_counters[my_group] = 0u;
                    }
                    asm volatile("bar.sync 3, 256;" ::: "memory");
                }
            }
        }
    }

    if constexpr (CLUSTER == 2) {
        cluster_sync();
        pdl_trigger();
    } else if constexpr (FUSE_ARGMAX) {
        __syncthreads();
        pdl_trigger();
    }
}

// ------------------------------------------------------------------ FUSE_TOPK_LSE Persistent WGMMA Kernel (P1-3)

__device__ __forceinline__ float2 merge_lse_pair(float2 a, float2 b) {
    if (b.y == 0.0f) return a;
    if (a.y == 0.0f) return b;
    if (b.x > a.x) {
        return make_float2(b.x, a.y * ex2_approx_f32((a.x - b.x) * kLog2e) + b.y);
    }
    return make_float2(a.x, a.y + b.y * ex2_approx_f32((b.x - a.x) * kLog2e));
}

__device__ __forceinline__ void warp_bitonic_sort_64_asc(std::uint64_t* a, int lane) {
#pragma unroll
    for (int size = 2; size <= 64; size <<= 1) {
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int block = lane / stride;
            const int off = lane & (stride - 1);
            const int i0 = block * (stride << 1) + off;
            const int i1 = i0 + stride;
            const bool asc = ((i0 & size) == 0);
            const std::uint64_t v0 = a[i0];
            const std::uint64_t v1 = a[i1];
            if (asc ? (v0 > v1) : (v0 < v1)) {
                a[i0] = v1;
                a[i1] = v0;
            }
            __syncwarp();
        }
    }
}

__device__ __forceinline__ void warp_bitonic_merge_64_desc(std::uint64_t* a, int lane) {
#pragma unroll
    for (int stride = 32; stride > 0; stride >>= 1) {
        const int block = lane / stride;
        const int off = lane & (stride - 1);
        const int i0 = block * (stride << 1) + off;
        const int i1 = i0 + stride;
        const std::uint64_t v0 = a[i0];
        const std::uint64_t v1 = a[i1];
        if (v0 < v1) {
            a[i0] = v1;
            a[i1] = v0;
        }
        __syncwarp();
    }
}

__device__ __noinline__ void topk_insert_4lane_slow(
    std::uint64_t* s_row, int top_k, int g, int tl, std::uint64_t cand_key, unsigned group_mask,
    std::uint64_t& my_min_key, int& my_min_slot, std::uint64_t& row_min_key, int& row_min_tl) {
    const unsigned g_warp_mask = 0xfu << (g * 4);
    unsigned gm = group_mask;
    while (gm != 0u) {
        const int src_tl = __ffs(static_cast<int>(gm)) - 1;
        gm &= (gm - 1u);
        const std::uint64_t k_in = __shfl_sync(g_warp_mask, cand_key, g * 4 + src_tl);
        if (k_in > row_min_key && tl == row_min_tl) {
            s_row[my_min_slot] = k_in;
            std::uint64_t best_min = 0xffffffffffffffffull;
            int best_slot = my_min_slot;
            for (int s = tl; s < top_k; s += 4) {
                const std::uint64_t v = s_row[s];
                if (v < best_min) {
                    best_min = v;
                    best_slot = s;
                }
            }
            my_min_key = best_min;
            my_min_slot = best_slot;
        }
        std::uint64_t mk = my_min_key;
        int mtl = tl;
        {
            const std::uint64_t ok = __shfl_xor_sync(g_warp_mask, mk, 1);
            const int otl = __shfl_xor_sync(g_warp_mask, mtl, 1);
            if (ok < mk || (ok == mk && otl < mtl)) { mk = ok; mtl = otl; }
        }
        {
            const std::uint64_t ok = __shfl_xor_sync(g_warp_mask, mk, 2);
            const int otl = __shfl_xor_sync(g_warp_mask, mtl, 2);
            if (ok < mk || (ok == mk && otl < mtl)) { mk = ok; mtl = otl; }
        }
        row_min_key = mk;
        row_min_tl = mtl;
    }
}

__device__ __forceinline__ void topk_insert_4lane(
    std::uint64_t* s_row, int top_k, int g, int tl, std::uint64_t cand_key,
    std::uint64_t& my_min_key, int& my_min_slot, std::uint64_t& row_min_key, int& row_min_tl) {
    const unsigned bmask = __ballot_sync(0xffffffffu, cand_key > row_min_key);
    const unsigned gmask = (bmask >> (g * 4)) & 0xfu;
    if (gmask != 0u) {
        topk_insert_4lane_slow(s_row, top_k, g, tl, cand_key, gmask, my_min_key, my_min_slot, row_min_key, row_min_tl);
    }
}

template <int STAGES = 4>
__global__ void __launch_bounds__(kThreads, 1) lm_head_wgmma_topk_lse_kernel(
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b,
    const __grid_constant__ WgmmaParams p) {
    constexpr int kBM = 128;
    constexpr int BN = 128;
    constexpr int kAStageBytes = kBM * kBK * 2;
    constexpr int kBStageBytes = BN * kBK * 2;
    constexpr int kStageBytes = kAStageBytes + kBStageBytes;
    constexpr int kPipeBytes = (STAGES * kStageBytes + 1023) & ~1023;
    constexpr int kTopkBufBytes = kBM * kMaxTopK * static_cast<int>(sizeof(std::uint64_t));
    constexpr int kEpiBytes = ((kTopkBufBytes + kBM * static_cast<int>(sizeof(TokMeta))) + 1023) & ~1023;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    __shared__ std::uint32_t s_is_last;
    std::uint8_t* pipe_base = smem_raw;
    std::uint8_t* epi_base = smem_raw + kPipeBytes;
    std::uint64_t* bars = reinterpret_cast<std::uint64_t*>(epi_base + kEpiBytes);
    std::uint64_t* full_bar = bars;
    std::uint64_t* empty_bar = bars + STAGES;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int top_k = p.top_k;

    const bool dynamic_ctrl = (p.any_unforced_row_dev != nullptr || p.active_row_count != nullptr);
    int eff_T = p.T;
    if (dynamic_ctrl) {
        pdl_wait();
        if (p.active_row_count != nullptr) {
            eff_T = ld_global_i32_coherent(p.active_row_count);
            if (eff_T <= 0) {
                pdl_trigger();
                return;
            }
            if (eff_T > p.T) eff_T = p.T;
        } else if (p.any_unforced_row_dev != nullptr && ld_global_i32_coherent(p.any_unforced_row_dev) == 0) {
            if (p.forced_tokens == nullptr) {
                pdl_trigger();
                return;
            }
            __shared__ std::uint32_t s_any_invalid;
            if (tid == 0) s_any_invalid = 0u;
            __syncthreads();
            for (int t = tid; t < p.T; t += kThreads) {
                std::int32_t ftok = -1;
                const int state = classify_forced_row(
                    t, p.total_vocab, p.vocab_begin, p.W,
                    p.banned_bitmask, p.banned_is_global, p.banned_words,
                    p.forced_tokens, p.forced_tokens_capacity,
                    p.grammar_active, p.grammar_active_capacity,
                    p.bitmask_per_row, p.row_requests,
                    p.dynamic_banned_tokens, p.dynamic_banned_capacity,
                    true, ftok);
                if (state == kRowActive) atomicOr(&s_any_invalid, 1u);
            }
            __syncthreads();
            if (s_any_invalid == 0u) {
                if (blockIdx.x == 0) {
                    for (int t = tid; t < p.T; t += kThreads) {
                        std::int32_t ftok = -1;
                        const int state = classify_forced_row(
                            t, p.total_vocab, p.vocab_begin, p.W,
                            p.banned_bitmask, p.banned_is_global, p.banned_words,
                            p.forced_tokens, p.forced_tokens_capacity,
                            p.grammar_active, p.grammar_active_capacity,
                            p.bitmask_per_row, p.row_requests,
                            p.dynamic_banned_tokens, p.dynamic_banned_capacity,
                            true, ftok);
                        if (state == kRowForced) {
                            emit_forced_topk_lse(
                                p.out_vals, p.out_ids, p.out_lse_max, p.out_lse_sum,
                                t, top_k, ftok, p.vocab_begin, p.W);
                        } else {
                            emit_empty_topk_lse(
                                p.out_vals, p.out_ids, p.out_lse_max, p.out_lse_sum,
                                t, top_k);
                        }
                    }
                    __syncthreads();
                }
                pdl_trigger();
                return;
            }
        }
    }

    const int max_groups = (p.T + kBM - 1) / kBM;
    const int eff_groups = (eff_T + kBM - 1) / kBM;
    const int num_w_tiles = (p.W + BN - 1) / BN;
    const int grid_ctas = static_cast<int>(gridDim.x);
    const int ctas_per_group = grid_ctas / max_groups;
    const int my_group = static_cast<int>(blockIdx.x) % max_groups;
    if (my_group >= eff_groups) {
        if (!dynamic_ctrl) pdl_wait();
        pdl_trigger();
        return;
    }
    const int my_group_rank = static_cast<int>(blockIdx.x) / max_groups;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&full_bar[s], 1u);
            mbarrier_init(&empty_bar[s], static_cast<std::uint32_t>(kConsumerWarps));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (!dynamic_ctrl) pdl_wait();

    if (wg == 0) {
        warpgroup_reg_dealloc<40>();
        if (tid == 0) {
            int stage = 0;
            std::uint32_t empty_phase = 0;
            bool wrapped = false;
            const int m0 = my_group * kBM;
            for (int n_tile = my_group_rank; n_tile < num_w_tiles; n_tile += ctas_per_group) {
                const int n0 = n_tile * BN;
                for (int kt = 0; kt < kKTiles; ++kt) {
                    if (wrapped) mbarrier_wait_parity(&empty_bar[stage], empty_phase);
                    std::uint8_t* a_dst = pipe_base + stage * kStageBytes;
                    std::uint8_t* b_dst = a_dst + kAStageBytes;
                    const int k0 = kt * kBK;
                    mbarrier_arrive_expect_tx(&full_bar[stage], static_cast<std::uint32_t>(kStageBytes));
                    tma_load_2d(a_dst, &map_a, k0, m0, &full_bar[stage]);
                    tma_load_2d(b_dst, &map_b, k0, n0, &full_bar[stage]);
                    if (++stage == STAGES) {
                        stage = 0;
                        if (wrapped) empty_phase ^= 1u;
                        wrapped = true;
                    }
                }
            }
        }
    } else {
        warpgroup_reg_alloc<232>();
        const int cwg = wg - 1;
        const int wg_tid = tid & 127;
        const int ctid = cwg * 128 + wg_tid;
        const int warp = wg_tid >> 5;
        const int lane = wg_tid & 31;
        const int g = lane >> 2;
        const int tl = lane & 3;
        const int r0 = warp * 16 + g;
        const int r1 = r0 + 8;
        const int lr0 = cwg * 64 + r0;
        const int lr1 = cwg * 64 + r1;
        const int group_base = my_group * kBM;
        const int c0 = group_base + lr0;
        const int c1 = group_base + lr1;
        const bool ok0 = (c0 < eff_T);
        const bool ok1 = (c1 < eff_T);

        std::uint64_t* s_topk = reinterpret_cast<std::uint64_t*>(epi_base);
        TokMeta* s_tok_meta = reinterpret_cast<TokMeta*>(s_topk + kBM * kMaxTopK);

        // Zero s_topk[128][64] and populate s_tok_meta[128].
        for (int i = ctid; i < kBM * kMaxTopK; i += kConsumerThreads) {
            s_topk[i] = 0ull;
        }
        if (ctid < kBM) {
            const int comp_row = group_base + ctid;
            s_tok_meta[ctid] = (comp_row < eff_T)
                                   ? load_tok_meta(p, comp_row)
                                   : TokMeta{-1, -1, {-1, -1, -1, -1}};
        }
        asm volatile("bar.sync 3, 256;" ::: "memory");

        std::uint64_t* s_row0 = s_topk + lr0 * kMaxTopK;
        std::uint64_t* s_row1 = s_topk + lr1 * kMaxTopK;
        std::uint64_t my_min_k0 = (tl < top_k) ? 0ull : 0xffffffffffffffffull;
        std::uint64_t my_min_k1 = (tl < top_k) ? 0ull : 0xffffffffffffffffull;
        int my_min_s0 = tl;
        int my_min_s1 = tl;
        std::uint64_t row_min_k0 = 0ull;
        std::uint64_t row_min_k1 = 0ull;
        int row_min_tl0 = 0;
        int row_min_tl1 = 0;

        float2 lse0 = make_float2(-CUDART_INF_F, 0.0f);
        float2 lse1 = make_float2(-CUDART_INF_F, 0.0f);

        const bool has_gram = (p.grammar_bitmask != nullptr);
        const bool has_dban = (p.dynamic_banned_tokens != nullptr);
        const TokMeta meta0 = s_tok_meta[lr0];
        const TokMeta meta1 = s_tok_meta[lr1];
        const std::int32_t* gr0 =
            (has_gram && meta0.g_idx >= 0)
                ? (p.grammar_bitmask + static_cast<std::size_t>(meta0.g_idx) * p.grammar_stride_words)
                : nullptr;
        const std::int32_t* gr1 =
            (has_gram && meta1.g_idx >= 0)
                ? (p.grammar_bitmask + static_cast<std::size_t>(meta1.g_idx) * p.grammar_stride_words)
                : nullptr;
        const int bm_base = (p.bitmask_is_sharded != 0) ? 0 : p.vocab_begin;

        const std::uint64_t da_base0 = make_wgmma_desc_128b(pipe_base + cwg * 8192);
        const std::uint64_t db_base0 = make_wgmma_desc_128b(pipe_base + kAStageBytes);
        constexpr std::uint64_t kStageDescStep = static_cast<std::uint64_t>(kStageBytes >> 4);
        std::uint64_t da_cur = da_base0;
        std::uint64_t db_cur = db_base0;
        float acc[64];

        int stage = 0;
        std::uint32_t full_phase = 0;
        auto release_stage = [&](int rel_stage) {
            if (lane == 0) mbarrier_arrive(&empty_bar[rel_stage]);
        };
        auto advance_stage = [&]() {
            if (++stage == STAGES) {
                stage = 0;
                full_phase ^= 1u;
                da_cur = da_base0;
                db_cur = db_base0;
            } else {
                da_cur += kStageDescStep;
                db_cur += kStageDescStep;
            }
        };

        for (int n_tile = my_group_rank; n_tile < num_w_tiles; n_tile += ctas_per_group) {
            const int n0 = n_tile * BN;
            int prev_stage = stage;
            {
                mbarrier_wait_parity(&full_bar[stage], full_phase);
                const std::uint64_t da0 = da_cur;
                const std::uint64_t db0 = db_cur;
                wgmma_fence();
                wgmma_ss_m64n128k16<0>(da0, db0, acc);
                wgmma_ss_m64n128k16<1>(da0 + 2, db0 + 2, acc);
                wgmma_ss_m64n128k16<1>(da0 + 4, db0 + 4, acc);
                wgmma_ss_m64n128k16<1>(da0 + 6, db0 + 6, acc);
                wgmma_commit();
                advance_stage();
            }
            for (int kt = 1; kt < kKTiles; ++kt) {
                mbarrier_wait_parity(&full_bar[stage], full_phase);
                const std::uint64_t da0 = da_cur;
                const std::uint64_t db0 = db_cur;
                wgmma_fence();
                wgmma_ss_m64n128k16<1>(da0, db0, acc);
                wgmma_ss_m64n128k16<1>(da0 + 2, db0 + 2, acc);
                wgmma_ss_m64n128k16<1>(da0 + 4, db0 + 4, acc);
                wgmma_ss_m64n128k16<1>(da0 + 6, db0 + 6, acc);
                wgmma_commit();
                wgmma_wait<1>();
                release_stage(prev_stage);
                prev_stage = stage;
                advance_stage();
            }
            wgmma_wait<0>();
            release_stage(prev_stage);

            // Pass 1: Word-level bitmask loads (4 words / 128 cols!) + Tile Max + 32-bit allow mask.
            std::uint32_t allow0 = 0u;
            std::uint32_t allow1 = 0u;
            float tmax0 = -CUDART_INF_F;
            float tmax1 = -CUDART_INF_F;
            const TokMeta& m0_ref = s_tok_meta[lr0];
            const TokMeta& m1_ref = s_tok_meta[lr1];

#pragma unroll
            for (int jg = 0; jg < 4; ++jg) {
                const int v_blk = n0 + jg * 32;
                const std::uint32_t sban_w =
                    (v_blk < p.W)
                        ? load_static_banned_word32(
                              p.banned_bitmask, p.banned_is_global, p.banned_words, p.vocab_begin, v_blk)
                        : 0xffffffffu;
                const int g_w_idx = (bm_base + v_blk) >> 5;
                const bool g_w_ok = (g_w_idx >= 0 && g_w_idx < p.grammar_stride_words);
                const int bm_bit_rem = (bm_base + v_blk) & 31;
                std::uint32_t g0_w = 0xffffffffu;
                std::uint32_t g1_w = 0xffffffffu;
                if (gr0 != nullptr) {
                    const std::uint32_t lo = g_w_ok ? static_cast<std::uint32_t>(ld_global_i32_coherent(gr0 + g_w_idx)) : 0u;
                    if (bm_bit_rem == 0) {
                        g0_w = lo;
                    } else {
                        const std::uint32_t hi =
                            (g_w_idx + 1 >= 0 && g_w_idx + 1 < p.grammar_stride_words)
                                ? static_cast<std::uint32_t>(ld_global_i32_coherent(gr0 + g_w_idx + 1))
                                : 0u;
                        g0_w = __funnelshift_r(lo, hi, bm_bit_rem);
                    }
                }
                if (gr1 != nullptr) {
                    const std::uint32_t lo = g_w_ok ? static_cast<std::uint32_t>(ld_global_i32_coherent(gr1 + g_w_idx)) : 0u;
                    if (bm_bit_rem == 0) {
                        g1_w = lo;
                    } else {
                        const std::uint32_t hi =
                            (g_w_idx + 1 >= 0 && g_w_idx + 1 < p.grammar_stride_words)
                                ? static_cast<std::uint32_t>(ld_global_i32_coherent(gr1 + g_w_idx + 1))
                                : 0u;
                        g1_w = __funnelshift_r(lo, hi, bm_bit_rem);
                    }
                }
                const std::uint32_t eff0_w = g0_w & ~sban_w;
                const std::uint32_t eff1_w = g1_w & ~sban_w;

#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = jg * 4 + jj;
                    const int bit0 = jj * 8 + tl * 2;
                    const int v = v_blk + bit0;
                    if (v < p.W) {
                        const int gid0 = p.vocab_begin + v;
                        if (ok0 && (((eff0_w >> bit0) & 1u) != 0u) && (!has_dban || !is_dyn_banned(m0_ref, gid0))) {
                            allow0 |= (1u << (2 * j));
                            tmax0 = fmaxf(tmax0, acc[j * 4 + 0]);
                        }
                        if (ok1 && (((eff1_w >> bit0) & 1u) != 0u) && (!has_dban || !is_dyn_banned(m1_ref, gid0))) {
                            allow1 |= (1u << (2 * j));
                            tmax1 = fmaxf(tmax1, acc[j * 4 + 2]);
                        }
                    }
                    if (v + 1 < p.W) {
                        const int gid1 = p.vocab_begin + v + 1;
                        if (ok0 && (((eff0_w >> (bit0 + 1)) & 1u) != 0u) && (!has_dban || !is_dyn_banned(m0_ref, gid1))) {
                            allow0 |= (1u << (2 * j + 1));
                            tmax0 = fmaxf(tmax0, acc[j * 4 + 1]);
                        }
                        if (ok1 && (((eff1_w >> (bit0 + 1)) & 1u) != 0u) && (!has_dban || !is_dyn_banned(m1_ref, gid1))) {
                            allow1 |= (1u << (2 * j + 1));
                            tmax1 = fmaxf(tmax1, acc[j * 4 + 3]);
                        }
                    }
                }
            }

            // Pass 2: 4-lane Tile LSE + Online Merge.
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

            float tsum0 = 0.0f;
            float tsum1 = 0.0f;
            if (tmax0 > -CUDART_INF_F) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((allow0 >> (2 * j)) & 1u) tsum0 += ex2_approx_f32((acc[j * 4 + 0] - tmax0) * kLog2e);
                    if ((allow0 >> (2 * j + 1)) & 1u) tsum0 += ex2_approx_f32((acc[j * 4 + 1] - tmax0) * kLog2e);
                }
            }
            if (tmax1 > -CUDART_INF_F) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((allow1 >> (2 * j)) & 1u) tsum1 += ex2_approx_f32((acc[j * 4 + 2] - tmax1) * kLog2e);
                    if ((allow1 >> (2 * j + 1)) & 1u) tsum1 += ex2_approx_f32((acc[j * 4 + 3] - tmax1) * kLog2e);
                }
            }
            tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
            tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
            tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
            tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
            if (ok0 && tsum0 > 0.0f) lse0 = merge_lse_pair(lse0, make_float2(tmax0, tsum0));
            if (ok1 && tsum1 > 0.0f) lse1 = merge_lse_pair(lse1, make_float2(tmax1, tsum1));

            // Pass 3: Tile-level warp fast-reject + 4-lane Top-K insertion!
            // If tmax <= row_min_key across all 8 rows in the warp, skip ALL 32 insertions in 1 instruction!
            const bool tile_can0 = (tmax0 > -CUDART_INF_F) && (make_key(tmax0, 0u) > row_min_k0);
            if (__ballot_sync(0xffffffffu, tile_can0) != 0u) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int gid0 = p.vocab_begin + n0 + j * 8 + tl * 2;
                    const std::uint64_t k00 = ((allow0 >> (2 * j)) & 1u) ? make_key(acc[j * 4 + 0], static_cast<std::uint32_t>(gid0)) : 0ull;
                    const std::uint64_t k01 = ((allow0 >> (2 * j + 1)) & 1u) ? make_key(acc[j * 4 + 1], static_cast<std::uint32_t>(gid0 + 1)) : 0ull;
                    topk_insert_4lane(s_row0, top_k, g, tl, k00, my_min_k0, my_min_s0, row_min_k0, row_min_tl0);
                    topk_insert_4lane(s_row0, top_k, g, tl, k01, my_min_k0, my_min_s0, row_min_k0, row_min_tl0);
                }
            }
            const bool tile_can1 = (tmax1 > -CUDART_INF_F) && (make_key(tmax1, 0u) > row_min_k1);
            if (__ballot_sync(0xffffffffu, tile_can1) != 0u) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int gid0 = p.vocab_begin + n0 + j * 8 + tl * 2;
                    const std::uint64_t k10 = ((allow1 >> (2 * j)) & 1u) ? make_key(acc[j * 4 + 2], static_cast<std::uint32_t>(gid0)) : 0ull;
                    const std::uint64_t k11 = ((allow1 >> (2 * j + 1)) & 1u) ? make_key(acc[j * 4 + 3], static_cast<std::uint32_t>(gid0 + 1)) : 0ull;
                    topk_insert_4lane(s_row1, top_k, g, tl, k10, my_min_k1, my_min_s1, row_min_k1, row_min_tl1);
                    topk_insert_4lane(s_row1, top_k, g, tl, k11, my_min_k1, my_min_s1, row_min_k1, row_min_tl1);
                }
            }
        }

        // Write CTA's per-row LSE & Top-K partials to global scratch.
        if (tl == 0) {
            if (ok0) p.lse_partials[static_cast<std::size_t>(c0) * p.argmax_partials_stride + my_group_rank] = lse0;
            if (ok1) p.lse_partials[static_cast<std::size_t>(c1) * p.argmax_partials_stride + my_group_rank] = lse1;
        }
        asm volatile("bar.sync 3, 256;" ::: "memory");

        const int active_n = min(kBM, eff_T - group_base);
        const int cwarp = ctid >> 5;  // 0..7
        for (int tok = cwarp; tok < active_n; tok += kConsumerWarps) {
            const int c_idx = group_base + tok;
            std::uint64_t* dst =
                p.topk_partials + (static_cast<std::size_t>(c_idx) * p.argmax_partials_stride + my_group_rank) * top_k;
            const std::uint64_t* src = s_topk + tok * kMaxTopK;
            for (int k = lane; k < top_k; k += 32) {
                dst[k] = src[k];
            }
        }
        asm volatile("bar.sync 3, 256;" ::: "memory");

        if (ctid == 0) {
            __threadfence();
            std::uint32_t old;
            asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                         : "=r"(old) : "l"(&p.argmax_counters[my_group]) : "memory");
            s_is_last = (old == static_cast<std::uint32_t>(ctas_per_group - 1)) ? 1u : 0u;
        }
        asm volatile("bar.sync 3, 256;" ::: "memory");
        const bool is_last = (s_is_last != 0u);
        asm volatile("bar.sync 3, 256;" ::: "memory");

        if (is_last) {
            // Reuse s_topk SMEM: 8 warps * 128 uint64 = 8 KiB (well inside 64 KiB).
            std::uint64_t* w_a = s_topk + cwarp * 128;
            std::uint64_t* w_b = w_a + 64;
            for (int tok = cwarp; tok < active_n; tok += kConsumerWarps) {
                const int c_idx = group_base + tok;
                const int orig_t = s_tok_meta[tok].orig_t;

                // 1) Merge LSE across ctas_per_group.
                const float2* lse_row = p.lse_partials + static_cast<std::size_t>(c_idx) * p.argmax_partials_stride;
                float2 lse_acc = make_float2(-CUDART_INF_F, 0.0f);
                for (int r = lane; r < ctas_per_group; r += 32) {
                    lse_acc = merge_lse_pair(lse_acc, lse_row[r]);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float om = __shfl_xor_sync(0xffffffffu, lse_acc.x, off);
                    const float os = __shfl_xor_sync(0xffffffffu, lse_acc.y, off);
                    lse_acc = merge_lse_pair(lse_acc, make_float2(om, os));
                }
                if (lane == 0) {
                    p.out_lse_max[orig_t] = lse_acc.x;
                    p.out_lse_sum[orig_t] = lse_acc.y;
                }

                // 2) Merge Top-K (K <= 64) via 1-warp Batcher Bitonic Top-64 merge (exact descending).
                w_a[lane] = 0ull;
                w_a[lane + 32] = 0ull;
                __syncwarp();
                for (int r = 0; r < ctas_per_group; ++r) {
                    const std::uint64_t* chunk =
                        p.topk_partials + (static_cast<std::size_t>(c_idx) * p.argmax_partials_stride + r) * top_k;
                    const std::uint64_t v0 = (lane < top_k) ? chunk[lane] : 0ull;
                    const std::uint64_t v1 = (lane + 32 < top_k) ? chunk[lane + 32] : 0ull;
                    std::uint64_t cmax = key_max(v0, v1);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        cmax = key_max(cmax, __shfl_xor_sync(0xffffffffu, cmax, off));
                    }
                    if (cmax <= w_a[top_k - 1]) continue;
                    w_b[lane] = v0;
                    w_b[lane + 32] = v1;
                    __syncwarp();
                    warp_bitonic_sort_64_asc(w_b, lane);
                    w_a[lane] = key_max(w_a[lane], w_b[lane]);
                    w_a[lane + 32] = key_max(w_a[lane + 32], w_b[lane + 32]);
                    __syncwarp();
                    warp_bitonic_merge_64_desc(w_a, lane);
                }

                float* out_v = p.out_vals + static_cast<std::size_t>(orig_t) * top_k;
                std::int32_t* out_i = p.out_ids + static_cast<std::size_t>(orig_t) * top_k;
                for (int k = lane; k < top_k; k += 32) {
                    const std::uint64_t key = w_a[k];
                    if (key == 0ull) {
                        out_v[k] = -CUDART_INF_F;
                        out_i[k] = -1;
                    } else {
                        out_v[k] = key_val(key);
                        out_i[k] = static_cast<std::int32_t>(key_token(key));
                    }
                }
            }
            if (ctid == 0) {
                p.argmax_counters[my_group] = 0u;
            }
            asm volatile("bar.sync 3, 256;" ::: "memory");
        }
    }
    __syncthreads();
    pdl_trigger();
}

// ------------------------------------------------------------------ 1-CTA Forced-Row Compaction (P1-1)

__global__ void __launch_bounds__(256) build_active_row_map_pdl_kernel(
    int T,
    int vocab_begin,
    int W,
    int total_vocab,
    int top_k,  // 0 = logits only, 1 = FUSE_ARGMAX, >1 = FUSE_TOPK_LSE
    const std::uint32_t* __restrict__ banned_bitmask,
    int banned_is_global,
    int banned_words,
    const std::int32_t* __restrict__ forced_tokens,
    int forced_tokens_capacity,
    const std::uint8_t* __restrict__ grammar_active,
    int grammar_active_capacity,
    int bitmask_per_row,
    const std::int32_t* __restrict__ row_requests,
    const std::int32_t* __restrict__ dynamic_banned_tokens,
    int dynamic_banned_capacity,
    const std::int32_t* __restrict__ any_unforced_row_dev,
    std::int32_t* __restrict__ active_row_map,
    std::int32_t* __restrict__ active_row_count,
    float* __restrict__ out_vals,
    std::int32_t* __restrict__ out_ids,
    float* __restrict__ out_lse_max,
    float* __restrict__ out_lse_sum) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    pdl_trigger();

    const bool all_forced_hint =
        (any_unforced_row_dev != nullptr && ld_global_i32_coherent(any_unforced_row_dev) == 0);

    if (forced_tokens == nullptr && all_forced_hint) {
        if (tid == 0) *active_row_count = 0;
        return;
    }

    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];
    __shared__ int s_chunk_tot;

    int running = 0;
    for (int base = 0; base < T; base += 256) {
        const int t = base + tid;
        bool active = false;
        if (t < T) {
            std::int32_t ftok = -1;
            const int state = classify_forced_row(
                t, total_vocab, vocab_begin, W,
                banned_bitmask, banned_is_global, banned_words,
                forced_tokens, forced_tokens_capacity,
                grammar_active, grammar_active_capacity,
                bitmask_per_row, row_requests,
                dynamic_banned_tokens, dynamic_banned_capacity,
                all_forced_hint, ftok);
            if (state == kRowForced) {
                if (out_vals != nullptr && out_ids != nullptr) {
                    if (out_lse_max != nullptr && out_lse_sum != nullptr) {
                        emit_forced_topk_lse(out_vals, out_ids, out_lse_max, out_lse_sum, t, top_k, ftok, vocab_begin, W);
                    } else {
                        emit_forced_argmax(out_vals, out_ids, t, ftok, vocab_begin, W);
                    }
                }
            } else if (state == kRowPaddingSkip) {
                if (out_vals != nullptr && out_ids != nullptr) {
                    if (out_lse_max != nullptr && out_lse_sum != nullptr) {
                        emit_empty_topk_lse(out_vals, out_ids, out_lse_max, out_lse_sum, t, top_k);
                    } else {
                        out_vals[t] = -CUDART_INF_F;
                        out_ids[t] = -1;
                    }
                }
            } else {
                active = true;
            }
        }
        const unsigned mask = __ballot_sync(0xffffffffu, active);
        const int w_cnt = __popc(mask);
        const int l_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[warp] = w_cnt;
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                s_warp_off[w] = acc;
                acc += s_warp_cnt[w];
            }
            s_chunk_tot = acc;
        }
        __syncthreads();
        if (active) {
            active_row_map[running + s_warp_off[warp] + l_off] = t;
        }
        running += s_chunk_tot;
        __syncthreads();
    }
    if (tid == 0) {
        *active_row_count = running;
    }
}

// ------------------------------------------------------------------ Fast RMSNorm & Strided/Compacted PDL helpers
__device__ __forceinline__ uint4 ld_global_u4_coherent(const uint4* addr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr)
                 : "memory");
    return v;
}

__global__ void __launch_bounds__(320) rmsnorm_bf16_5120_pdl_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint64_t x_stride,
    const std::uint16_t* __restrict__ w,
    std::uint16_t* __restrict__ out,
    float eps,
    int T_out,
    int block_size,
    int active_steps,
    int total_vocab,
    int vocab_begin,
    int W,
    const std::uint32_t* __restrict__ banned_bitmask,
    int banned_is_global,
    int banned_words,
    const std::int32_t* __restrict__ any_unforced_row_dev,
    const std::int32_t* __restrict__ active_row_map,
    const std::int32_t* __restrict__ active_row_count,
    const std::int32_t* __restrict__ forced_tokens,
    int forced_tokens_capacity,
    const std::uint8_t* __restrict__ grammar_active,
    int grammar_active_capacity,
    int bitmask_per_row,
    const std::int32_t* __restrict__ row_requests,
    const std::int32_t* __restrict__ dynamic_banned_tokens,
    int dynamic_banned_capacity,
    std::uint32_t* __restrict__ local_row_max_ord = nullptr) {
    const int out_row = static_cast<int>(blockIdx.x);
    if (out_row >= T_out) return;

    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(w);
    const bool has_skip_ctrl =
        (any_unforced_row_dev != nullptr || active_row_count != nullptr || forced_tokens != nullptr);

    uint4 wv0, wv1;
    if (!has_skip_ctrl) {
        // Baseline fast path: prefetch norm weights before pdl_wait.
        wv0 = __ldg(w_row + tid);
        wv1 = __ldg(w_row + tid + 320);
    }

    pdl_wait();
    if (tid == 0 && local_row_max_ord != nullptr) {
        local_row_max_ord[out_row] = 0u;
    }
    pdl_trigger();

    int logical_row = out_row;
    if (active_row_count != nullptr) {
        const int act_cnt = ld_global_i32_coherent(active_row_count);
        if (out_row >= act_cnt) return;
        logical_row = ld_global_i32_coherent(active_row_map + out_row);
    } else if (forced_tokens != nullptr) {
        const bool all_forced_hint =
            (any_unforced_row_dev != nullptr && ld_global_i32_coherent(any_unforced_row_dev) == 0);
        std::int32_t ftok = -1;
        const int state = classify_forced_row(
            out_row, total_vocab, vocab_begin, W,
            banned_bitmask, banned_is_global, banned_words,
            forced_tokens, forced_tokens_capacity,
            grammar_active, grammar_active_capacity,
            bitmask_per_row, row_requests,
            dynamic_banned_tokens, dynamic_banned_capacity,
            all_forced_hint, ftok);
        if (state != kRowActive) return;
    } else if (any_unforced_row_dev != nullptr && ld_global_i32_coherent(any_unforced_row_dev) == 0) {
        return;
    }

    if (has_skip_ctrl) {
        wv0 = __ldg(w_row + tid);
        wv1 = __ldg(w_row + tid + 320);
    }

    const int src_row = (active_steps > 0 && active_steps < block_size)
        ? ((logical_row / active_steps) * block_size + (logical_row % active_steps))
        : logical_row;

    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<std::uint64_t>(src_row) * x_stride);
    uint4* o_row = reinterpret_cast<uint4*>(out + static_cast<std::uint64_t>(out_row) * kK);

    const uint4 xv0 = ld_global_u4_coherent(x_row + tid);
    const uint4 xv1 = ld_global_u4_coherent(x_row + tid + 320);

    float sq = 0.0f;
    {
        const std::uint32_t words[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float f0 = __uint_as_float(words[j] << 16);
            const float f1 = __uint_as_float(words[j] & 0xffff0000u);
            sq = fmaf(f0, f0, sq);
            sq = fmaf(f1, f1, sq);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float warp_sq[10];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();

    float tot = (lane < 10) ? warp_sq[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    const float rrms = rsqrtf(tot * (1.0f / static_cast<float>(kK)) + eps);

    auto emit = [&](int idx, uint4 xv, uint4 wv) {
        const std::uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const std::uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        std::uint32_t ow[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = __uint_as_float(xw[j] << 16);
            const float x1 = __uint_as_float(xw[j] & 0xffff0000u);
            const float w0 = __uint_as_float(ww[j] << 16);
            const float w1 = __uint_as_float(ww[j] & 0xffff0000u);
            const __nv_bfloat162 bf2 = __floats2bfloat162_rn((x0 * rrms) * w0, (x1 * rrms) * w1);
            ow[j] = *reinterpret_cast<const std::uint32_t*>(&bf2);
        }
        o_row[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    };
    emit(tid, xv0, wv0);
    emit(tid + 320, xv1, wv1);
}

// Fused RMSNorm + Per-Row Dynamic FP8 E4M3 Quantization for Draft LM Head (K = 5120, 320 threads/CTA).
// Supports optional strided (block_size, active_steps) zero-copy row selection.
__global__ void __launch_bounds__(320) rmsnorm_quant_fp8_5120_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint64_t x_stride,
    const std::uint16_t* __restrict__ w,
    std::uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    float eps,
    int T_out,
    int block_size,
    int active_steps) {
    const int out_row = static_cast<int>(blockIdx.x);
    if (out_row >= T_out) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int src_row = (active_steps > 0 && active_steps < block_size)
        ? ((out_row / active_steps) * block_size + (out_row % active_steps))
        : out_row;

    const uint4* w_row = reinterpret_cast<const uint4*>(w);
    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<std::uint64_t>(src_row) * x_stride);
    const uint4 wv0 = __ldg(w_row + tid);
    const uint4 wv1 = __ldg(w_row + tid + 320);
    const uint4 xv0 = __ldg(x_row + tid);
    const uint4 xv1 = __ldg(x_row + tid + 320);

    float xf[16];
    float sq = 0.0f;
    {
        const std::uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float f0 = __uint_as_float(xw[j] << 16);
            const float f1 = __uint_as_float(xw[j] & 0xffff0000u);
            xf[2 * j + 0] = f0;
            xf[2 * j + 1] = f1;
            sq = fmaf(f0, f0, sq);
            sq = fmaf(f1, f1, sq);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_warp[10];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();

    float tot = (lane < 10) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    const float rrms = rsqrtf(tot * (1.0f / static_cast<float>(kK)) + eps);

    float yf[16];
    float amax = 0.0f;
    {
        const std::uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w0 = __uint_as_float(ww[j] << 16);
            const float w1 = __uint_as_float(ww[j] & 0xffff0000u);
            const float y0 = (xf[2 * j + 0] * rrms) * w0;
            const float y1 = (xf[2 * j + 1] * rrms) * w1;
            yf[2 * j + 0] = y0;
            yf[2 * j + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __syncthreads();
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    float g_amax = (lane < 10) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) g_amax = fmaxf(g_amax, __shfl_xor_sync(0xffffffffu, g_amax, off));
    const float scale = fmaxf(g_amax, 1e-12f) * (1.0f / 448.0f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) out_scales[out_row] = scale;

    auto cvt_e4m3x2 = [](float a, float b) -> std::uint16_t {
        std::uint16_t res;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(a), "f"(b));
        return res;
    };

    auto pack_8fp8 = [&](int base_i) -> uint2 {
        std::uint16_t h0 = cvt_e4m3x2(yf[base_i + 0] * inv_scale, yf[base_i + 1] * inv_scale);
        std::uint16_t h1 = cvt_e4m3x2(yf[base_i + 2] * inv_scale, yf[base_i + 3] * inv_scale);
        std::uint16_t h2 = cvt_e4m3x2(yf[base_i + 4] * inv_scale, yf[base_i + 5] * inv_scale);
        std::uint16_t h3 = cvt_e4m3x2(yf[base_i + 6] * inv_scale, yf[base_i + 7] * inv_scale);
        return make_uint2(static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16),
                          static_cast<std::uint32_t>(h2) | (static_cast<std::uint32_t>(h3) << 16));
    };

    uint2* o_row = reinterpret_cast<uint2*>(out_fp8 + static_cast<std::uint64_t>(out_row) * kK);
    o_row[tid] = pack_8fp8(0);
    o_row[tid + 320] = pack_8fp8(8);
}

__global__ void __launch_bounds__(320) compact_strided_bf16_5120_pdl_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint64_t x_stride,
    std::uint16_t* __restrict__ out,
    int T_out,
    int block_size,
    int active_steps,
    const std::int32_t* __restrict__ active_row_map,
    const std::int32_t* __restrict__ active_row_count,
    std::uint32_t* __restrict__ local_row_max_ord = nullptr) {
    const int out_row = static_cast<int>(blockIdx.x);
    if (out_row >= T_out) return;
    pdl_wait();
    if (threadIdx.x == 0 && local_row_max_ord != nullptr) {
        local_row_max_ord[out_row] = 0u;
    }
    pdl_trigger();
    int logical_row = out_row;
    if (active_row_count != nullptr) {
        const int act_cnt = ld_global_i32_coherent(active_row_count);
        if (out_row >= act_cnt) return;
        logical_row = ld_global_i32_coherent(active_row_map + out_row);
    }
    const int src_row = (active_steps > 0 && active_steps < block_size)
        ? ((logical_row / active_steps) * block_size + (logical_row % active_steps))
        : logical_row;
    const int tid = threadIdx.x;
    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<std::uint64_t>(src_row) * x_stride);
    uint4* o_row = reinterpret_cast<uint4*>(out + static_cast<std::uint64_t>(out_row) * kK);
    o_row[tid] = ld_global_u4_coherent(x_row + tid);
    o_row[tid + 320] = ld_global_u4_coherent(x_row + tid + 320);
}

// ------------------------------------------------------------------ Sparse-Vocab LM-Head GEMV (P2-2)
// Directly gathers only the U allowed rows of BF16 W_head [U, 5120] (250x HBM BW reduction vs full W).
// 320 threads/CTA = exact divisor of K=5120 (2 x uint4 = 16 BF16/thread).
// Unpacks w_row ONCE into 16 FP32 regs, loops over T in register-blocked tiles of 8 rows with 1 sync/tile!

__global__ void __launch_bounds__(320, 3) lm_head_sparse_vocab_kernel(
    const std::uint16_t* __restrict__ x_norm,
    std::uint64_t x_stride,
    const std::uint16_t* __restrict__ w_head,
    const std::int32_t* __restrict__ allowed_local_ids,
    const std::int32_t* __restrict__ allowed_count_dev,
    float* __restrict__ out_logits,
    std::uint64_t out_stride,
    int T,
    int U_cap,
    int W,
    int block_size,
    int active_steps) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..9
    const int lane = tid & 31;

    __shared__ float s_warp[8][10];

    // Always complete PDL wait BEFORE reading allowed_count_dev or allowed_local_ids
    // so an immediate PDL predecessor producing either buffer is strictly visible.
    pdl_wait();
    pdl_trigger();

    const bool has_dev_cnt = (allowed_count_dev != nullptr);
    const int eff_u = has_dev_cnt ? min(U_cap, max(0, ld_global_i32_coherent(allowed_count_dev))) : U_cap;

    for (int u = static_cast<int>(blockIdx.x); u < U_cap; u += static_cast<int>(gridDim.x)) {
        const std::int32_t local_id = (u < eff_u) ? ld_global_i32_coherent(allowed_local_ids + u) : -1;
        const bool valid_u = (local_id >= 0 && local_id < W);

        if (!valid_u) {
            for (int t = tid; t < T; t += 320) {
                out_logits[static_cast<std::uint64_t>(t) * out_stride + u] = -CUDART_INF_F;
            }
            continue;
        }

        // Load & unpack W_head[local_id, 0..5119] ONCE into 16 FP32 regs.
        const uint4* w_row = reinterpret_cast<const uint4*>(
            w_head + static_cast<std::uint64_t>(local_id) * kK);
        const uint4 wv0 = __ldg(w_row + tid);
        const uint4 wv1 = __ldg(w_row + tid + 320);

        float wf[16];
        {
            const std::uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                wf[2 * j + 0] = __uint_as_float(ww[j] << 16);
                wf[2 * j + 1] = __uint_as_float(ww[j] & 0xffff0000u);
            }
        }

        for (int t0 = 0; t0 < T; t0 += 8) {
            const int chunk_t = min(8, T - t0);
            for (int ti = 0; ti < chunk_t; ++ti) {
                const int t = t0 + ti;
                const int src_t = (active_steps > 0 && active_steps < block_size)
                    ? ((t / active_steps) * block_size + (t % active_steps))
                    : t;
                const uint4* x_row = reinterpret_cast<const uint4*>(
                    x_norm + static_cast<std::uint64_t>(src_t) * x_stride);
                const uint4 xv0 = ld_global_u4_coherent(x_row + tid);
                const uint4 xv1 = ld_global_u4_coherent(x_row + tid + 320);
                const std::uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float x0 = __uint_as_float(xw[j] << 16);
                    const float x1 = __uint_as_float(xw[j] & 0xffff0000u);
                    acc = fmaf(x0, wf[2 * j + 0], acc);
                    acc = fmaf(x1, wf[2 * j + 1], acc);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor_sync(0xffffffffu, acc, off);
                }
                if (lane == 0) {
                    s_warp[ti][warp] = acc;
                }
            }
            __syncthreads();

            if (warp < chunk_t) {
                float tot = (lane < 10) ? s_warp[warp][lane] : 0.0f;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tot += __shfl_xor_sync(0xffffffffu, tot, off);
                }
                if (lane == 0) {
                    out_logits[static_cast<std::uint64_t>(t0 + warp) * out_stride + u] = tot;
                }
            }
            if (t0 + 8 < T) __syncthreads();
        }
    }
}

inline CUresult make_bf16_tma_map(
    CUtensorMap* out_map, const void* ptr, int rows, std::uint64_t row_stride_elems, int box_rows) {
    *out_map = {};
    const std::uint64_t gdim[2] = {static_cast<std::uint64_t>(kK), static_cast<std::uint64_t>(rows)};
    const std::uint64_t gstr[1] = {row_stride_elems * sizeof(std::uint16_t)};
    const std::uint32_t bdim[2] = {static_cast<std::uint32_t>(kBK), static_cast<std::uint32_t>(box_rows)};
    const std::uint32_t estr[2] = {1u, 1u};
    return cuTensorMapEncodeTiled(
        out_map,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        const_cast<void*>(ptr),
        gdim,
        gstr,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

}  // namespace keel_deepseek_v41::lm_head::wgmma
