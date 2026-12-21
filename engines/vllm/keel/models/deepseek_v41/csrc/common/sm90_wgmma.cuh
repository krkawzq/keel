#pragma once

// Shared Hopper SM90a WGMMA descriptor construction, fences, and BF16 / FP8
// warp-group matrix multiply-accumulate intrinsics.

#include "common/sm90_tma.cuh"

// --------------------------------------------------------------------------
// WGMMA descriptors, fences, and base m64n8 intrinsics
// --------------------------------------------------------------------------

namespace deepseek_v41::kernels::sm90a::wgmma {

inline constexpr int kWarpgroupThreads = 128;

enum class Swizzle : std::uint64_t {
    none = 0,
    bytes_128 = 1,
    bytes_64 = 2,
    bytes_32 = 3,
};

struct SharedDescriptor {
    std::uint64_t bits;
};

// The tile start and both byte offsets use 16-byte units in 14-bit fields.
// pattern_origin is the shared address at which the swizzle repeats. It can
// be omitted when that address lies on the mode's repeat boundary.
__device__ __forceinline__ SharedDescriptor make_shared_descriptor(
    const void* tile, std::uint32_t leading_bytes, std::uint32_t stride_bytes,
    Swizzle swizzle = Swizzle::none, std::uint32_t pattern_origin = 0) {
    constexpr std::uint32_t address_mask = 0x3ffffu;
    const std::uint64_t start = (shared_address(tile) & address_mask) >> 4;
    const std::uint64_t leading = (leading_bytes & address_mask) >> 4;
    const std::uint64_t stride = (stride_bytes & address_mask) >> 4;

    const auto mode = static_cast<std::uint64_t>(swizzle);
    // Repeat boundaries for 128B, 64B and 32B swizzles are 1024B, 512B and 256B.
    const std::uint32_t repeat_bytes = 2048u >> mode;
    const bool aligned_origin = (pattern_origin & (repeat_bytes - 1)) == 0;
    const std::uint64_t base = swizzle == Swizzle::none || aligned_origin
        ? 0u : (pattern_origin >> 7) & 7u;
    return {start | (leading << 16) | (stride << 32) | (base << 49) | (mode << 62)};
}

// All 128 threads execute the MMA and group operations convergently. Fence
// before the first MMA and after ordinary accesses to accumulator registers.
// Wait for the committing group before reading its accumulator or reusing
// its operand storage.
__device__ __forceinline__ void fence() {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int PendingGroups = 0>
__device__ __forceinline__ void wait_group() {
    static_assert(PendingGroups >= 0 && PendingGroups <= 7);
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(PendingGroups) : "memory");
}

enum class Accumulate { overwrite, add };
enum class Major { k = 0, mn = 1 };

struct AccumulatorM64N8 {
    float values[4];
};

// Map the four FP32 registers owned by each thread to the 64x8 output tile.
constexpr __host__ __device__ int accumulator_row(int thread_in_warpgroup, int element) {
    const int warp = thread_in_warpgroup / 32;
    const int lane = thread_in_warpgroup % 32;
    return warp * 16 + lane / 4 + (element / 2) * 8;
}

constexpr __host__ __device__ int accumulator_col(int thread_in_warpgroup, int element) {
    return (thread_in_warpgroup % 4) * 2 + element % 2;
}

// Overwrite starts a new accumulator. Add consumes the values of its previous MMA.
template <Accumulate Mode, Major MajorA = Major::k, Major MajorB = Major::k>
__device__ __forceinline__ void mma_async_m64n8k16_bf16(
    SharedDescriptor a, SharedDescriptor b, AccumulatorM64N8& accum) {
    auto& c = accum.values;
    if constexpr (Mode == Accumulate::overwrite) {
        asm volatile(
            "{ .reg .pred add; setp.ne.b32 add, 0, 0;"
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3}, %4, %5, add, 1, 1, %6, %7; }"
            : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
            : "l"(a.bits), "l"(b.bits), "n"(static_cast<int>(MajorA)), "n"(static_cast<int>(MajorB))
            : "memory");
    } else {
        asm volatile(
            "{ .reg .pred add; setp.ne.b32 add, 1, 0;"
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3}, %4, %5, add, 1, 1, %6, %7; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "l"(a.bits), "l"(b.bits), "n"(static_cast<int>(MajorA)), "n"(static_cast<int>(MajorB))
            : "memory");
    }
}

// E4M3 operands are K-major. The caller applies block scales.
template <Accumulate Mode>
__device__ __forceinline__ void mma_async_m64n8k32_e4m3(
    SharedDescriptor a, SharedDescriptor b, AccumulatorM64N8& accum) {
    auto& c = accum.values;
    if constexpr (Mode == Accumulate::overwrite) {
        asm volatile(
            "{ .reg .pred add; setp.ne.b32 add, 0, 0;"
            "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3}, %4, %5, add, 1, 1; }"
            : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
            : "l"(a.bits), "l"(b.bits)
            : "memory");
    } else {
        asm volatile(
            "{ .reg .pred add; setp.ne.b32 add, 1, 0;"
            "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3}, %4, %5, add, 1, 1; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "l"(a.bits), "l"(b.bits)
            : "memory");
    }
}

}  // namespace deepseek_v41::kernels::sm90a::wgmma

// --------------------------------------------------------------------------
// Parameterized WGMMA FP8/BF16 multi-N tile intrinsics
// --------------------------------------------------------------------------

namespace deepseek_v41::kernels::sm90a::wgmma {

// m64nN accumulator: each thread owns N / 2 FP32 values. Element e of thread
// t sits at row accumulator_row(t, e % 4) and column 8 * (e / 4) +
// accumulator_col(t, e % 4).
template <int N>
struct Accumulator {
    static_assert(N % 8 == 0 && N >= 8 && N <= 256);
    float values[N / 2];
};

template <int N>
struct Mma;

template <>
struct Mma<8> {
    // Both operands are K-major shared-memory tiles. Overwrite starts a new
    // accumulator; add consumes the values of the previous MMA.
    template <Accumulate Mode>
    __device__ __forceinline__ static void e4m3(SharedDescriptor a, SharedDescriptor b, Accumulator<8>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %6, 0;"
            "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3}, %4, %5, p, 1, 1; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }

    template <Accumulate Mode>
    __device__ __forceinline__ static void bf16(SharedDescriptor a, SharedDescriptor b, Accumulator<8>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %6, 0;"
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }
};

template <>
struct Mma<16> {
    // Both operands are K-major shared-memory tiles. Overwrite starts a new
    // accumulator; add consumes the values of the previous MMA.
    template <Accumulate Mode>
    __device__ __forceinline__ static void e4m3(SharedDescriptor a, SharedDescriptor b, Accumulator<16>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %10, 0;"
            "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }

    template <Accumulate Mode>
    __device__ __forceinline__ static void bf16(SharedDescriptor a, SharedDescriptor b, Accumulator<16>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %10, 0;"
            "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }
};

template <>
struct Mma<32> {
    // Both operands are K-major shared-memory tiles. Overwrite starts a new
    // accumulator; add consumes the values of the previous MMA.
    template <Accumulate Mode>
    __device__ __forceinline__ static void e4m3(SharedDescriptor a, SharedDescriptor b, Accumulator<32>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %18, 0;"
            "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }

    template <Accumulate Mode>
    __device__ __forceinline__ static void bf16(SharedDescriptor a, SharedDescriptor b, Accumulator<32>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %18, 0;"
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }
};

template <>
struct Mma<64> {
    // Both operands are K-major shared-memory tiles. Overwrite starts a new
    // accumulator; add consumes the values of the previous MMA.
    template <Accumulate Mode>
    __device__ __forceinline__ static void e4m3(SharedDescriptor a, SharedDescriptor b, Accumulator<64>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %34, 0;"
            "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }

    template <Accumulate Mode>
    __device__ __forceinline__ static void bf16(SharedDescriptor a, SharedDescriptor b, Accumulator<64>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %34, 0;"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }
};

template <>
struct Mma<128> {
    // Both operands are K-major shared-memory tiles. Overwrite starts a new
    // accumulator; add consumes the values of the previous MMA.
    template <Accumulate Mode>
    __device__ __forceinline__ static void e4m3(SharedDescriptor a, SharedDescriptor b, Accumulator<128>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %66, 0;"
            "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]), "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]), "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]), "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }

    template <Accumulate Mode>
    __device__ __forceinline__ static void bf16(SharedDescriptor a, SharedDescriptor b, Accumulator<128>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %66, 0;"
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]), "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]), "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]), "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }
};

template <>
struct Mma<256> {
    // Both operands are K-major shared-memory tiles. Overwrite starts a new
    // accumulator; add consumes the values of the previous MMA.
    template <Accumulate Mode>
    __device__ __forceinline__ static void e4m3(SharedDescriptor a, SharedDescriptor b, Accumulator<256>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %130, 0;"
            "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]), "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]), "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]), "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63]), "+f"(c[64]), "+f"(c[65]), "+f"(c[66]), "+f"(c[67]), "+f"(c[68]), "+f"(c[69]), "+f"(c[70]), "+f"(c[71]), "+f"(c[72]), "+f"(c[73]), "+f"(c[74]), "+f"(c[75]), "+f"(c[76]), "+f"(c[77]), "+f"(c[78]), "+f"(c[79]), "+f"(c[80]), "+f"(c[81]), "+f"(c[82]), "+f"(c[83]), "+f"(c[84]), "+f"(c[85]), "+f"(c[86]), "+f"(c[87]), "+f"(c[88]), "+f"(c[89]), "+f"(c[90]), "+f"(c[91]), "+f"(c[92]), "+f"(c[93]), "+f"(c[94]), "+f"(c[95]), "+f"(c[96]), "+f"(c[97]), "+f"(c[98]), "+f"(c[99]), "+f"(c[100]), "+f"(c[101]), "+f"(c[102]), "+f"(c[103]), "+f"(c[104]), "+f"(c[105]), "+f"(c[106]), "+f"(c[107]), "+f"(c[108]), "+f"(c[109]), "+f"(c[110]), "+f"(c[111]), "+f"(c[112]), "+f"(c[113]), "+f"(c[114]), "+f"(c[115]), "+f"(c[116]), "+f"(c[117]), "+f"(c[118]), "+f"(c[119]), "+f"(c[120]), "+f"(c[121]), "+f"(c[122]), "+f"(c[123]), "+f"(c[124]), "+f"(c[125]), "+f"(c[126]), "+f"(c[127])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }

    template <Accumulate Mode>
    __device__ __forceinline__ static void bf16(SharedDescriptor a, SharedDescriptor b, Accumulator<256>& accum) {
        auto& c = accum.values;
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %130, 0;"
            "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]), "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]), "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]), "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63]), "+f"(c[64]), "+f"(c[65]), "+f"(c[66]), "+f"(c[67]), "+f"(c[68]), "+f"(c[69]), "+f"(c[70]), "+f"(c[71]), "+f"(c[72]), "+f"(c[73]), "+f"(c[74]), "+f"(c[75]), "+f"(c[76]), "+f"(c[77]), "+f"(c[78]), "+f"(c[79]), "+f"(c[80]), "+f"(c[81]), "+f"(c[82]), "+f"(c[83]), "+f"(c[84]), "+f"(c[85]), "+f"(c[86]), "+f"(c[87]), "+f"(c[88]), "+f"(c[89]), "+f"(c[90]), "+f"(c[91]), "+f"(c[92]), "+f"(c[93]), "+f"(c[94]), "+f"(c[95]), "+f"(c[96]), "+f"(c[97]), "+f"(c[98]), "+f"(c[99]), "+f"(c[100]), "+f"(c[101]), "+f"(c[102]), "+f"(c[103]), "+f"(c[104]), "+f"(c[105]), "+f"(c[106]), "+f"(c[107]), "+f"(c[108]), "+f"(c[109]), "+f"(c[110]), "+f"(c[111]), "+f"(c[112]), "+f"(c[113]), "+f"(c[114]), "+f"(c[115]), "+f"(c[116]), "+f"(c[117]), "+f"(c[118]), "+f"(c[119]), "+f"(c[120]), "+f"(c[121]), "+f"(c[122]), "+f"(c[123]), "+f"(c[124]), "+f"(c[125]), "+f"(c[126]), "+f"(c[127])
            : "l"(a.bits), "l"(b.bits), "n"(Mode == Accumulate::add ? 1 : 0)
            : "memory");
    }
};

}  // namespace deepseek_v41::kernels::sm90a::wgmma
