#pragma once

// SM90a WGMMA primitives and MXFP4-to-E4M3 fold helpers for Lightning Indexer C1 rescore.

#include "indexer/indexer_fold_table.cuh"

#include <cstdint>

namespace keel_deepseek_v41::indexer {

inline constexpr int kHeads = 32;
inline constexpr int kHeadDim = 128;
inline constexpr int kPackedBytesPerHead = 64;
inline constexpr int kScaleGroups = 4;
inline constexpr int kScaleGroupSize = 32;
inline constexpr int kTopK = 512;
inline constexpr int kCandidateBlockSize = 8;
inline constexpr int kTilePositions = 64;
inline constexpr int kBlocksPerTile = kTilePositions / kCandidateBlockSize;  // 8

__device__ __forceinline__ std::uint32_t smem_u32(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void fence_proxy_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void fence_barrier_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbarrier_init(std::uint64_t* bar, std::uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_inval(std::uint64_t* bar) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];"
                 :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(std::uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(std::uint64_t* bar, std::uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(std::uint64_t* bar, std::uint32_t phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "WAIT_LOOP_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
        "@!p bra WAIT_LOOP_%=;\n\t"
        "}"
        :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}

__device__ __forceinline__ void cp_async_bulk_shared_global(
    void* dst_smem, const void* src_global, std::uint32_t bytes, std::uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(smem_u32(dst_smem)), "l"(src_global), "r"(bytes), "r"(smem_u32(bar))
        : "memory");
}

template <int RegCount>
__device__ __forceinline__ void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(RegCount) : "memory");
}

template <int RegCount>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(RegCount) : "memory");
}

__device__ __forceinline__ uint4 ldcs_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ std::uint32_t ldcs_u32(const std::uint32_t* ptr) {
    std::uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ void rs_issue_four_m64n32(float (&d)[16],
                                                     const std::uint32_t (&a)[4][4],
                                                     const std::uint64_t (&b)[4]) {
    asm volatile(
        "{\n\t"
        ".reg .pred p_set, p_add;\n\t"
        "setp.ne.b32 p_set, 0, 0;\n\t"
        "setp.ne.b32 p_add, 1, 0;\n\t"
        "wgmma.fence.sync.aligned;\n\t"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "{%16,%17,%18,%19}, %32, p_set, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "{%20,%21,%22,%23}, %33, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "{%24,%25,%26,%27}, %34, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "{%28,%29,%30,%31}, %35, p_add, 1, 1;\n\t"
        "wgmma.commit_group.sync.aligned;\n\t"
        "}"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]),
          "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]),
          "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15])
        : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]),
          "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]),
          "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]),
          "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]),
          "l"(b[0]), "l"(b[1]), "l"(b[2]), "l"(b[3])
        : "memory");
}

__device__ __forceinline__ void rs_issue_four_m64n128(float (&d)[64],
                                                      const std::uint32_t (&a)[4][4],
                                                      const std::uint64_t (&b)[4]) {
    asm volatile(
        "{\n\t"
        ".reg .pred p_set, p_add;\n\t"
        "setp.ne.b32 p_set, 0, 0;\n\t"
        "setp.ne.b32 p_add, 1, 0;\n\t"
        "wgmma.fence.sync.aligned;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "{%64,%65,%66,%67}, %80, p_set, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "{%68,%69,%70,%71}, %81, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "{%72,%73,%74,%75}, %82, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "{%76,%77,%78,%79}, %83, p_add, 1, 1;\n\t"
        "wgmma.commit_group.sync.aligned;\n\t"
        "}"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]), "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]), "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15]),
          "=&f"(d[16]), "=&f"(d[17]), "=&f"(d[18]), "=&f"(d[19]), "=&f"(d[20]), "=&f"(d[21]), "=&f"(d[22]), "=&f"(d[23]),
          "=&f"(d[24]), "=&f"(d[25]), "=&f"(d[26]), "=&f"(d[27]), "=&f"(d[28]), "=&f"(d[29]), "=&f"(d[30]), "=&f"(d[31]),
          "=&f"(d[32]), "=&f"(d[33]), "=&f"(d[34]), "=&f"(d[35]), "=&f"(d[36]), "=&f"(d[37]), "=&f"(d[38]), "=&f"(d[39]),
          "=&f"(d[40]), "=&f"(d[41]), "=&f"(d[42]), "=&f"(d[43]), "=&f"(d[44]), "=&f"(d[45]), "=&f"(d[46]), "=&f"(d[47]),
          "=&f"(d[48]), "=&f"(d[49]), "=&f"(d[50]), "=&f"(d[51]), "=&f"(d[52]), "=&f"(d[53]), "=&f"(d[54]), "=&f"(d[55]),
          "=&f"(d[56]), "=&f"(d[57]), "=&f"(d[58]), "=&f"(d[59]), "=&f"(d[60]), "=&f"(d[61]), "=&f"(d[62]), "=&f"(d[63])
        : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]),
          "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]),
          "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]),
          "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]),
          "l"(b[0]), "l"(b[1]), "l"(b[2]), "l"(b[3])
        : "memory");
}

// Native 5-row (N = 160 = 5 * 32 heads) Register-A / Shared-B FP8 WGMMA in ONE commit group!
// Split into 4 single-step inline asms (<= 86 regs per asm) so ptxas compiles cleanly under
// 96-reg entry / 112-reg setmaxnreg while issuing 4 back-to-back QGMMA instructions.
__device__ __forceinline__ void wgmma_m64n160k32_e4m3_set(float (&d)[80], const std::uint32_t* a, std::uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0; "
        "wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, "
        "{%80,%81,%82,%83}, %84, p, 1, 1; }"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]), "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]), "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15]),
          "=&f"(d[16]), "=&f"(d[17]), "=&f"(d[18]), "=&f"(d[19]), "=&f"(d[20]), "=&f"(d[21]), "=&f"(d[22]), "=&f"(d[23]),
          "=&f"(d[24]), "=&f"(d[25]), "=&f"(d[26]), "=&f"(d[27]), "=&f"(d[28]), "=&f"(d[29]), "=&f"(d[30]), "=&f"(d[31]),
          "=&f"(d[32]), "=&f"(d[33]), "=&f"(d[34]), "=&f"(d[35]), "=&f"(d[36]), "=&f"(d[37]), "=&f"(d[38]), "=&f"(d[39]),
          "=&f"(d[40]), "=&f"(d[41]), "=&f"(d[42]), "=&f"(d[43]), "=&f"(d[44]), "=&f"(d[45]), "=&f"(d[46]), "=&f"(d[47]),
          "=&f"(d[48]), "=&f"(d[49]), "=&f"(d[50]), "=&f"(d[51]), "=&f"(d[52]), "=&f"(d[53]), "=&f"(d[54]), "=&f"(d[55]),
          "=&f"(d[56]), "=&f"(d[57]), "=&f"(d[58]), "=&f"(d[59]), "=&f"(d[60]), "=&f"(d[61]), "=&f"(d[62]), "=&f"(d[63]),
          "=&f"(d[64]), "=&f"(d[65]), "=&f"(d[66]), "=&f"(d[67]), "=&f"(d[68]), "=&f"(d[69]), "=&f"(d[70]), "=&f"(d[71]),
          "=&f"(d[72]), "=&f"(d[73]), "=&f"(d[74]), "=&f"(d[75]), "=&f"(d[76]), "=&f"(d[77]), "=&f"(d[78]), "=&f"(d[79])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
        : "memory");
}

__device__ __forceinline__ void wgmma_m64n160k32_e4m3_add(float (&d)[80], const std::uint32_t* a, std::uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
        "wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, "
        "{%80,%81,%82,%83}, %84, p, 1, 1; }"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
          "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
          "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
        : "memory");
}

__device__ __forceinline__ void rs_issue_four_m64n160(float (&d)[80],
                                                      const std::uint32_t (&a)[4][4],
                                                      const std::uint64_t (&b)[4]) {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    wgmma_m64n160k32_e4m3_set(d, a[0], b[0]);
    wgmma_m64n160k32_e4m3_add(d, a[1], b[1]);
    wgmma_m64n160k32_e4m3_add(d, a[2], b[2]);
    wgmma_m64n160k32_e4m3_add(d, a[3], b[3]);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

// No-swizzle K-major descriptor for FP16 head-weight matrix W2 (leading=128B, stride=256B).
__device__ __forceinline__ std::uint64_t make_w2_descriptor(const std::uint8_t* w2_base, int chunk_t) {
    const std::uint64_t addr = (smem_u32(w2_base + chunk_t * 256) & 0x3ffffu) >> 4;
    return addr | (static_cast<std::uint64_t>(128 >> 4) << 16) |
           (static_cast<std::uint64_t>(256 >> 4) << 32);
}

// Fused ReLU + FP16 conversion + back-to-back 8x m64n8k16 RS-WGMMA head reduction.
// Converts all 64 FP32 accumulators into 32 packed FP16x2 registers first (releasing acc[64]),
// then issues all 8 m64n8k16 instructions back-to-back in one commit group with zero DEPBAR stalls.
__device__ __forceinline__ void rs_relu_reduce_8x_m64n8k16(float (&d)[4],
                                                           const float (&acc)[64],
                                                           std::uint64_t w2_base) {
    std::uint32_t ha[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            asm volatile("cvt.rn.relu.f16x2.f32 %0, %1, %2;"
                         : "=r"(ha[t][r])
                         : "f"(acc[8 * t + 2 * r + 1]), "f"(acc[8 * t + 2 * r]));
        }
    }
    const std::uint64_t b0 = w2_base;
    const std::uint64_t b1 = w2_base + 16ull;
    const std::uint64_t b2 = w2_base + 32ull;
    const std::uint64_t b3 = w2_base + 48ull;
    const std::uint64_t b4 = w2_base + 64ull;
    const std::uint64_t b5 = w2_base + 80ull;
    const std::uint64_t b6 = w2_base + 96ull;
    const std::uint64_t b7 = w2_base + 112ull;
    asm volatile(
        "{\n\t"
        ".reg .pred p_set, p_add;\n\t"
        "setp.ne.b32 p_set, 0, 0;\n\t"
        "setp.ne.b32 p_add, 1, 0;\n\t"
        "wgmma.fence.sync.aligned;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %36, p_set, 1, 1, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%8,%9,%10,%11}, %37, p_add, 1, 1, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%12,%13,%14,%15}, %38, p_add, 1, 1, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%16,%17,%18,%19}, %39, p_add, 1, 1, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%20,%21,%22,%23}, %40, p_add, 1, 1, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%24,%25,%26,%27}, %41, p_add, 1, 1, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%28,%29,%30,%31}, %42, p_add, 1, 1, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%32,%33,%34,%35}, %43, p_add, 1, 1, 0;\n\t"
        "wgmma.commit_group.sync.aligned;\n\t"
        "}"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3])
        : "r"(ha[0][0]), "r"(ha[0][1]), "r"(ha[0][2]), "r"(ha[0][3]),
          "r"(ha[1][0]), "r"(ha[1][1]), "r"(ha[1][2]), "r"(ha[1][3]),
          "r"(ha[2][0]), "r"(ha[2][1]), "r"(ha[2][2]), "r"(ha[2][3]),
          "r"(ha[3][0]), "r"(ha[3][1]), "r"(ha[3][2]), "r"(ha[3][3]),
          "r"(ha[4][0]), "r"(ha[4][1]), "r"(ha[4][2]), "r"(ha[4][3]),
          "r"(ha[5][0]), "r"(ha[5][1]), "r"(ha[5][2]), "r"(ha[5][3]),
          "r"(ha[6][0]), "r"(ha[6][1]), "r"(ha[6][2]), "r"(ha[6][3]),
          "r"(ha[7][0]), "r"(ha[7][1]), "r"(ha[7][2]), "r"(ha[7][3]),
          "l"(b0), "l"(b1), "l"(b2), "l"(b3), "l"(b4), "l"(b5), "l"(b6), "l"(b7)
        : "memory");
}

// Fused ReLU + FP16 conversion + back-to-back 10x m64n8k16 RS-WGMMA head reduction for 5 rows (160 heads).
// Outputs rows 0..1 on quad=0, rows 2..3 on quad=1, and row 4 on quad=2 (d[0], d[2]).
// Computes w2 descriptors incrementally inside asm (only 1 u64 input -> saves 18 registers!).
__device__ __forceinline__ void rs_relu_reduce_10x_m64n8k16(float (&d)[4],
                                                            const float (&acc)[80],
                                                            std::uint64_t w2_base) {
    std::uint32_t ha[10][4];
#pragma unroll
    for (int t = 0; t < 10; ++t) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            asm volatile("cvt.rn.relu.f16x2.f32 %0, %1, %2;"
                         : "=r"(ha[t][r])
                         : "f"(acc[8 * t + 2 * r + 1]), "f"(acc[8 * t + 2 * r]));
        }
    }
    asm volatile(
        "{\n\t"
        ".reg .pred p_set, p_add;\n\t"
        ".reg .u64 b;\n\t"
        "setp.ne.b32 p_set, 0, 0;\n\t"
        "setp.ne.b32 p_add, 1, 0;\n\t"
        "mov.u64 b, %44;\n\t"
        "wgmma.fence.sync.aligned;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, b, p_set, 1, 1, 0;\n\t"
        "add.u64 b, b, 16;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%8,%9,%10,%11}, b, p_add, 1, 1, 0;\n\t"
        "add.u64 b, b, 16;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%12,%13,%14,%15}, b, p_add, 1, 1, 0;\n\t"
        "add.u64 b, b, 16;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%16,%17,%18,%19}, b, p_add, 1, 1, 0;\n\t"
        "add.u64 b, b, 16;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%20,%21,%22,%23}, b, p_add, 1, 1, 0;\n\t"
        "add.u64 b, b, 16;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%24,%25,%26,%27}, b, p_add, 1, 1, 0;\n\t"
        "add.u64 b, b, 16;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%28,%29,%30,%31}, b, p_add, 1, 1, 0;\n\t"
        "add.u64 b, b, 16;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%32,%33,%34,%35}, b, p_add, 1, 1, 0;\n\t"
        "add.u64 b, b, 16;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%36,%37,%38,%39}, b, p_add, 1, 1, 0;\n\t"
        "add.u64 b, b, 16;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%40,%41,%42,%43}, b, p_add, 1, 1, 0;\n\t"
        "wgmma.commit_group.sync.aligned;\n\t"
        "}"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3])
        : "r"(ha[0][0]), "r"(ha[0][1]), "r"(ha[0][2]), "r"(ha[0][3]),
          "r"(ha[1][0]), "r"(ha[1][1]), "r"(ha[1][2]), "r"(ha[1][3]),
          "r"(ha[2][0]), "r"(ha[2][1]), "r"(ha[2][2]), "r"(ha[2][3]),
          "r"(ha[3][0]), "r"(ha[3][1]), "r"(ha[3][2]), "r"(ha[3][3]),
          "r"(ha[4][0]), "r"(ha[4][1]), "r"(ha[4][2]), "r"(ha[4][3]),
          "r"(ha[5][0]), "r"(ha[5][1]), "r"(ha[5][2]), "r"(ha[5][3]),
          "r"(ha[6][0]), "r"(ha[6][1]), "r"(ha[6][2]), "r"(ha[6][3]),
          "r"(ha[7][0]), "r"(ha[7][1]), "r"(ha[7][2]), "r"(ha[7][3]),
          "r"(ha[8][0]), "r"(ha[8][1]), "r"(ha[8][2]), "r"(ha[8][3]),
          "r"(ha[9][0]), "r"(ha[9][1]), "r"(ha[9][2]), "r"(ha[9][3]),
          "l"(w2_base)
        : "memory");
}

__device__ __forceinline__ std::uint32_t relu_f16x2(float lo, float hi) {
    std::uint32_t r;
    asm volatile("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// D[64 x 8] (+)= A[64 x 16] (registers, FP16) * B[16 x 8] (shared, FP16, K-major).
__device__ __forceinline__ void wgmma_m64n8k16_rs_f16(
    float (&d)[4], const std::uint32_t (&a)[4], std::uint64_t desc_b, std::uint32_t accumulate) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %9, 0; "
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0; }"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(accumulate)
        : "memory");
}

// Shared-A / Shared-B WGMMA: M=64 (key positions), N=128 (4 query rows x 32 heads), K=32.
__device__ __forceinline__ void wgmma_m64n128k32_ss_e4m3(
    float* d, std::uint64_t desc_a, std::uint64_t desc_b, std::uint32_t accumulate) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %66, 0; "
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%64, %65, p, 1, 1; }"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(desc_a), "l"(desc_b), "r"(accumulate)
        : "memory");
}

// Back-to-back 4-step Shared-A / Shared-B WGMMA (K=128) in one commit group with zero spills.
__device__ __forceinline__ void ss_issue_four_m64n128(float (&d)[64],
                                                      const std::uint64_t (&a)[4],
                                                      const std::uint64_t (&b)[4]) {
    asm volatile(
        "{\n\t"
        ".reg .pred p_set, p_add;\n\t"
        "setp.ne.b32 p_set, 0, 0;\n\t"
        "setp.ne.b32 p_add, 1, 0;\n\t"
        "wgmma.fence.sync.aligned;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%64, %68, p_set, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%65, %69, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%66, %70, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%67, %71, p_add, 1, 1;\n\t"
        "wgmma.commit_group.sync.aligned;\n\t"
        "}"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]), "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]), "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15]),
          "=&f"(d[16]), "=&f"(d[17]), "=&f"(d[18]), "=&f"(d[19]), "=&f"(d[20]), "=&f"(d[21]), "=&f"(d[22]), "=&f"(d[23]),
          "=&f"(d[24]), "=&f"(d[25]), "=&f"(d[26]), "=&f"(d[27]), "=&f"(d[28]), "=&f"(d[29]), "=&f"(d[30]), "=&f"(d[31]),
          "=&f"(d[32]), "=&f"(d[33]), "=&f"(d[34]), "=&f"(d[35]), "=&f"(d[36]), "=&f"(d[37]), "=&f"(d[38]), "=&f"(d[39]),
          "=&f"(d[40]), "=&f"(d[41]), "=&f"(d[42]), "=&f"(d[43]), "=&f"(d[44]), "=&f"(d[45]), "=&f"(d[46]), "=&f"(d[47]),
          "=&f"(d[48]), "=&f"(d[49]), "=&f"(d[50]), "=&f"(d[51]), "=&f"(d[52]), "=&f"(d[53]), "=&f"(d[54]), "=&f"(d[55]),
          "=&f"(d[56]), "=&f"(d[57]), "=&f"(d[58]), "=&f"(d[59]), "=&f"(d[60]), "=&f"(d[61]), "=&f"(d[62]), "=&f"(d[63])
        : "l"(a[0]), "l"(a[1]), "l"(a[2]), "l"(a[3]),
          "l"(b[0]), "l"(b[1]), "l"(b[2]), "l"(b[3])
        : "memory");
}

// Back-to-back 4-step Shared-A / Shared-B WGMMA (M=64, N=32, K=128) — only 16 FP32 accumulators.
__device__ __forceinline__ void ss_issue_four_m64n32(float (&d)[16],
                                                     const std::uint64_t (&a)[4],
                                                     const std::uint64_t (&b)[4]) {
    asm volatile(
        "{\n\t"
        ".reg .pred p_set, p_add;\n\t"
        "setp.ne.b32 p_set, 0, 0;\n\t"
        "setp.ne.b32 p_add, 1, 0;\n\t"
        "wgmma.fence.sync.aligned;\n\t"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "%16, %20, p_set, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "%17, %21, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "%18, %22, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "%19, %23, p_add, 1, 1;\n\t"
        "wgmma.commit_group.sync.aligned;\n\t"
        "}"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]), "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]), "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15])
        : "l"(a[0]), "l"(a[1]), "l"(a[2]), "l"(a[3]),
          "l"(b[0]), "l"(b[1]), "l"(b[2]), "l"(b[3])
        : "memory");
}

// Back-to-back 4-step Shared-A / Shared-B WGMMA (M=64, N=64, K=128) — only 32 FP32 accumulators.
__device__ __forceinline__ void ss_issue_four_m64n64(float (&d)[32],
                                                     const std::uint64_t (&a)[4],
                                                     const std::uint64_t (&b)[4]) {
    asm volatile(
        "{\n\t"
        ".reg .pred p_set, p_add;\n\t"
        "setp.ne.b32 p_set, 0, 0;\n\t"
        "setp.ne.b32 p_add, 1, 0;\n\t"
        "wgmma.fence.sync.aligned;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %36, p_set, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%33, %37, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%34, %38, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%35, %39, p_add, 1, 1;\n\t"
        "wgmma.commit_group.sync.aligned;\n\t"
        "}"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]), "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]), "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15]),
          "=&f"(d[16]), "=&f"(d[17]), "=&f"(d[18]), "=&f"(d[19]), "=&f"(d[20]), "=&f"(d[21]), "=&f"(d[22]), "=&f"(d[23]),
          "=&f"(d[24]), "=&f"(d[25]), "=&f"(d[26]), "=&f"(d[27]), "=&f"(d[28]), "=&f"(d[29]), "=&f"(d[30]), "=&f"(d[31])
        : "l"(a[0]), "l"(a[1]), "l"(a[2]), "l"(a[3]),
          "l"(b[0]), "l"(b[1]), "l"(b[2]), "l"(b[3])
        : "memory");
}

// Back-to-back 4-step Shared-A / Shared-B WGMMA (N=160, K=128) for 5-row Verify (only 84 regs/asm!).
__device__ __forceinline__ void wgmma_m64n160k32_ss_set(float (&d)[80], std::uint64_t a, std::uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0; "
        "wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, "
        "%80, %81, p, 1, 1; }"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]), "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]), "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15]),
          "=&f"(d[16]), "=&f"(d[17]), "=&f"(d[18]), "=&f"(d[19]), "=&f"(d[20]), "=&f"(d[21]), "=&f"(d[22]), "=&f"(d[23]),
          "=&f"(d[24]), "=&f"(d[25]), "=&f"(d[26]), "=&f"(d[27]), "=&f"(d[28]), "=&f"(d[29]), "=&f"(d[30]), "=&f"(d[31]),
          "=&f"(d[32]), "=&f"(d[33]), "=&f"(d[34]), "=&f"(d[35]), "=&f"(d[36]), "=&f"(d[37]), "=&f"(d[38]), "=&f"(d[39]),
          "=&f"(d[40]), "=&f"(d[41]), "=&f"(d[42]), "=&f"(d[43]), "=&f"(d[44]), "=&f"(d[45]), "=&f"(d[46]), "=&f"(d[47]),
          "=&f"(d[48]), "=&f"(d[49]), "=&f"(d[50]), "=&f"(d[51]), "=&f"(d[52]), "=&f"(d[53]), "=&f"(d[54]), "=&f"(d[55]),
          "=&f"(d[56]), "=&f"(d[57]), "=&f"(d[58]), "=&f"(d[59]), "=&f"(d[60]), "=&f"(d[61]), "=&f"(d[62]), "=&f"(d[63]),
          "=&f"(d[64]), "=&f"(d[65]), "=&f"(d[66]), "=&f"(d[67]), "=&f"(d[68]), "=&f"(d[69]), "=&f"(d[70]), "=&f"(d[71]),
          "=&f"(d[72]), "=&f"(d[73]), "=&f"(d[74]), "=&f"(d[75]), "=&f"(d[76]), "=&f"(d[77]), "=&f"(d[78]), "=&f"(d[79])
        : "l"(a), "l"(b)
        : "memory");
}

__device__ __forceinline__ void wgmma_m64n160k32_ss_add(float (&d)[80], std::uint64_t a, std::uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
        "wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, "
        "%80, %81, p, 1, 1; }"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
          "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
          "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
        : "l"(a), "l"(b)
        : "memory");
}

__device__ __forceinline__ void ss_issue_four_m64n160(float (&d)[80],
                                                      std::uint64_t a0,
                                                      std::uint64_t b0) {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    wgmma_m64n160k32_ss_set(d, a0, b0);
    wgmma_m64n160k32_ss_add(d, a0 + 2ull, b0 + 2ull);
    wgmma_m64n160k32_ss_add(d, a0 + 4ull, b0 + 4ull);
    wgmma_m64n160k32_ss_add(d, a0 + 6ull, b0 + 6ull);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int PendingGroups = 0>
__device__ __forceinline__ void wgmma_wait_group() {
    static_assert(PendingGroups >= 0 && PendingGroups <= 7);
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(PendingGroups) : "memory");
}

__device__ __forceinline__ std::uint32_t prmt_b32(std::uint32_t a, std::uint32_t b, std::uint32_t sel) {
    std::uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// Register-A / Shared-B WGMMA: M=64 (key positions), N=32 (query heads), K=32 (E4M3 channels).
__device__ __forceinline__ void wgmma_m64n32k32_e4m3_set(float* d, const std::uint32_t* a, std::uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0; "
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "{%16,%17,%18,%19}, %20, p, 1, 1; }"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]),
          "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]),
          "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
        : "memory");
}

__device__ __forceinline__ void wgmma_m64n32k32_e4m3_add(float* d, const std::uint32_t* a, std::uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "{%16,%17,%18,%19}, %20, p, 1, 1; }"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
        : "memory");
}

// Register-A / Shared-B WGMMA: M=64 (key positions), N=128 (4 query rows x 32 heads), K=32.
__device__ __forceinline__ void wgmma_m64n128k32_e4m3_set(float* d, const std::uint32_t* a, std::uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0; "
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "{%64,%65,%66,%67}, %68, p, 1, 1; }"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]), "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]), "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15]),
          "=&f"(d[16]), "=&f"(d[17]), "=&f"(d[18]), "=&f"(d[19]), "=&f"(d[20]), "=&f"(d[21]), "=&f"(d[22]), "=&f"(d[23]),
          "=&f"(d[24]), "=&f"(d[25]), "=&f"(d[26]), "=&f"(d[27]), "=&f"(d[28]), "=&f"(d[29]), "=&f"(d[30]), "=&f"(d[31]),
          "=&f"(d[32]), "=&f"(d[33]), "=&f"(d[34]), "=&f"(d[35]), "=&f"(d[36]), "=&f"(d[37]), "=&f"(d[38]), "=&f"(d[39]),
          "=&f"(d[40]), "=&f"(d[41]), "=&f"(d[42]), "=&f"(d[43]), "=&f"(d[44]), "=&f"(d[45]), "=&f"(d[46]), "=&f"(d[47]),
          "=&f"(d[48]), "=&f"(d[49]), "=&f"(d[50]), "=&f"(d[51]), "=&f"(d[52]), "=&f"(d[53]), "=&f"(d[54]), "=&f"(d[55]),
          "=&f"(d[56]), "=&f"(d[57]), "=&f"(d[58]), "=&f"(d[59]), "=&f"(d[60]), "=&f"(d[61]), "=&f"(d[62]), "=&f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
        : "memory");
}

__device__ __forceinline__ void wgmma_m64n128k32_e4m3_add(float* d, const std::uint32_t* a, std::uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "{%64,%65,%66,%67}, %68, p, 1, 1; }"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
        : "memory");
}

// FoldTable, make_fold_table(), and fold_e4m3() are defined in indexer_fold_table.cuh.

// Convert both 16-bit halves (8 E2M1 nibbles) of `word` into two packed E4M3 uint32 words
// using independent prmt + lop3 instructions.
__device__ __forceinline__ uint2 fold_group8(std::uint32_t word, std::uint32_t lo, std::uint32_t hi) {
    uint2 result;
    asm(
        "{\n\t"
        ".reg .b32 w_hi, sel_lo, sel_hi, mag_lo, mag_hi, sign_lo, sign_hi;\n\t"
        "shr.u32 w_hi, %2, 16;\n\t"
        "and.b32 sel_lo, %2, 0x7777;\n\t"
        "and.b32 sel_hi, w_hi, 0x7777;\n\t"
        "prmt.b32 mag_lo, %3, %4, sel_lo;\n\t"
        "prmt.b32 mag_hi, %3, %4, sel_hi;\n\t"
        "prmt.b32 sign_lo, 0x80808080, 0x80808080, %2;\n\t"
        "prmt.b32 sign_hi, 0x80808080, 0x80808080, w_hi;\n\t"
        "shl.b32 sign_lo, sign_lo, 7;\n\t"
        "shl.b32 sign_hi, sign_hi, 7;\n\t"
        "lop3.b32 %0, mag_lo, sign_lo, 0x80808080, 0xf8;\n\t"
        "lop3.b32 %1, mag_hi, sign_hi, 0x80808080, 0xf8;\n\t"
        "}"
        : "=r"(result.x), "=r"(result.y)
        : "r"(word), "r"(lo), "r"(hi));
    return result;
}

// UE8M0 biased exponent -> IEEE FP32 power of two. Zero maps to 0.0f for zero-padded slots.
__device__ __forceinline__ float ue8m0_to_float(std::uint32_t e) {
    return __uint_as_float(e << 23);
}

// Canonicalize -0.0f to +0.0f and flush NaN (e.g. 0.0f * +INF from UE8M0=255) to +0.0f
// while preserving +/-INF and all finite scores bit-exactly across R1/MR5/L2WavePlan/G32.
__device__ __forceinline__ float sanitize_indexer_score(float v) {
    return (v == v) ? (v + 0.0f) : 0.0f;
}

__device__ __forceinline__ std::uint32_t max_scale_exp(std::uint32_t scales) {
    const std::uint32_t s0 = scales & 0xffu;
    const std::uint32_t s1 = (scales >> 8) & 0xffu;
    const std::uint32_t s2 = (scales >> 16) & 0xffu;
    const std::uint32_t s3 = scales >> 24;
    return max(max(s0, s1), max(s2, s3));
}

__device__ __forceinline__ std::uint32_t scale_diff_clamped(std::uint32_t scales, std::uint32_t emax, int group) {
    const std::uint32_t sg = (scales >> (8 * group)) & 0xffu;
    if (sg == 0u) return 13u;
    const std::uint32_t d = emax - sg;
    return d > 13u ? 13u : d;
}

// Physical byte offset in a 128B-swizzled K-major panel (row n, byte k in 0..127).
__device__ __forceinline__ int swizzle128(int n, int k) {
    return n * 128 + (((k >> 4) ^ (n & 7)) << 4) + (k & 15);
}

// K-major 128B-swizzled WGMMA descriptor for 1024B-aligned Q panel at K-step `k_step` (0..3).
__device__ __forceinline__ std::uint64_t make_q_descriptor(const std::uint8_t* q_panel, int k_step) {
    const std::uint64_t addr = (smem_u32(q_panel + k_step * 32) & 0x3ffffu) >> 4;
    return addr | (1ull << 16) | (static_cast<std::uint64_t>(1024 >> 4) << 32) | (1ull << 62);
}

// Bijection from (K-step 0..3, slot 0..31) to logical channel (0..127) matching
// direct per-group uint4 loads where lane (lane % 4) owns MXFP4 scale group c.
__device__ __forceinline__ int direct_slot_channel(int step, int slot) {
    const int c = (slot & 15) >> 2;
    return 32 * c + 8 * step + 4 * (slot >> 4) + (slot & 3);
}

// Hopper SM90a L2 cache residency policy hints:
// - `l2_policy_evict_first()`: streaming K-cache TMA loads that are consumed once and never reused,
//   preventing L2 eviction of hot `pos_scores` / `blk_scores` wave buffers!
// - `l2_policy_evict_last()`: pin `pos_scores` / `blk_scores` in the 50 MiB L2 for Stage 2 select!
__device__ __forceinline__ std::uint64_t l2_policy_evict_first() {
    std::uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ std::uint64_t l2_policy_evict_last() {
    std::uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ void cp_async_bulk_shared_global_hint(void* dst_smem,
                                                                 const void* src_global,
                                                                 std::uint32_t bytes,
                                                                 std::uint64_t* mbar,
                                                                 std::uint64_t cache_hint) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(smem_u32(dst_smem)), "l"(src_global), "r"(bytes), "r"(smem_u32(mbar)), "l"(cache_hint)
        : "memory");
}

__device__ __forceinline__ void st_global_wb_hint_f4(float4* dst, float4 v, std::uint64_t cache_hint) {
    asm volatile("st.global.wb.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(cache_hint)
                 : "memory");
}

__device__ __forceinline__ void st_global_wb_hint_f32(float* dst, float v, std::uint64_t cache_hint) {
    asm volatile("st.global.wb.L2::cache_hint.f32 [%0], %1, %2;"
                 :: "l"(dst), "f"(v), "l"(cache_hint)
                 : "memory");
}

__device__ __forceinline__ void st_global_wb_hint_u4(uint4* dst, uint4 v, std::uint64_t cache_hint) {
    asm volatile("st.global.wb.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(cache_hint)
                 : "memory");
}

__device__ __forceinline__ void st_global_wb_hint_u16(std::uint16_t* dst, std::uint16_t v, std::uint64_t cache_hint) {
    asm volatile("st.global.wb.L2::cache_hint.u16 [%0], %1, %2;"
                 :: "l"(dst), "h"(v), "l"(cache_hint)
                 : "memory");
}

}  // namespace keel_deepseek_v41::indexer
