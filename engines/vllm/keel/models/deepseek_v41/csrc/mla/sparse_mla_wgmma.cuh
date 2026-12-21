#pragma once

// m64nNk16 WGMMA with
// FP32 accumulators. RS takes A from four registers (the m64k16 fragment of
// each thread), SS from a shared-memory descriptor; B is always a descriptor.
// Accumulate::add consumes the previous values; overwrite starts fresh.

#include "common/sm90_wgmma.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla::mma {

using wgmma::Accumulate;
using wgmma::SharedDescriptor;

enum class Type { f16, bf16 };

template <int N> struct Acc { float v[N / 2]; };

template <int N, Type T> struct Wgmma;

template <> struct Wgmma<8, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<8>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %9, 0;"
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<8>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0;"
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
            "{%0,%1,%2,%3}, %4, %5, p, 1, 1, %7, %8; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<8, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<8>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %9, 0;"
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<8>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0;"
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3}, %4, %5, p, 1, 1, %7, %8; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<16, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<16>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %13, 0;"
            "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<16>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0;"
            "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, %11, %12; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<16, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<16>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %13, 0;"
            "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<16>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0;"
            "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, %11, %12; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<24, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<24>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %17, 0;"
            "wgmma.mma_async.sync.aligned.m64n24k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<24>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %14, 0;"
            "wgmma.mma_async.sync.aligned.m64n24k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, p, 1, 1, %15, %16; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<24, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<24>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %17, 0;"
            "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<24>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %14, 0;"
            "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, p, 1, 1, %15, %16; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<32, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<32>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %21, 0;"
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<32>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %18, 0;"
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, %19, %20; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<32, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<32>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %21, 0;"
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<32>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %18, 0;"
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, %19, %20; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<40, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<40>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %25, 0;"
            "wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<40>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %22, 0;"
            "wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, p, 1, 1, %23, %24; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<40, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<40>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %25, 0;"
            "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<40>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %22, 0;"
            "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, p, 1, 1, %23, %24; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<48, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<48>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %29, 0;"
            "wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<48>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %26, 0;"
            "wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1, 1, %27, %28; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<48, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<48>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %29, 0;"
            "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<48>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %26, 0;"
            "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1, 1, %27, %28; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<64, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<64>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0;"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<64>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %34, 0;"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, %35, %36; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<64, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<64>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0;"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<64>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %34, 0;"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, %35, %36; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<80, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<80>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %45, 0;"
            "wgmma.mma_async.sync.aligned.m64n80k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %44, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<80>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %42, 0;"
            "wgmma.mma_async.sync.aligned.m64n80k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, p, 1, 1, %43, %44; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<80, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<80>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %45, 0;"
            "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %44, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<80>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %42, 0;"
            "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, p, 1, 1, %43, %44; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<96, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<96>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %53, 0;"
            "wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<96>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %50, 0;"
            "wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, p, 1, 1, %51, %52; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<96, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<96>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %53, 0;"
            "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<96>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %50, 0;"
            "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, p, 1, 1, %51, %52; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<128, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<128>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %69, 0;"
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<128>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %66, 0;"
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, %67, %68; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<128, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<128>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %69, 0;"
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<128>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %66, 0;"
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, %67, %68; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<160, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<160>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %85, 0;"
            "wgmma.mma_async.sync.aligned.m64n160k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, {%80,%81,%82,%83}, %84, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63]), "+f"(c.v[64]), "+f"(c.v[65]), "+f"(c.v[66]), "+f"(c.v[67]), "+f"(c.v[68]), "+f"(c.v[69]), "+f"(c.v[70]), "+f"(c.v[71]), "+f"(c.v[72]), "+f"(c.v[73]), "+f"(c.v[74]), "+f"(c.v[75]), "+f"(c.v[76]), "+f"(c.v[77]), "+f"(c.v[78]), "+f"(c.v[79])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<160>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %82, 0;"
            "wgmma.mma_async.sync.aligned.m64n160k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, %80, %81, p, 1, 1, %83, %84; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63]), "+f"(c.v[64]), "+f"(c.v[65]), "+f"(c.v[66]), "+f"(c.v[67]), "+f"(c.v[68]), "+f"(c.v[69]), "+f"(c.v[70]), "+f"(c.v[71]), "+f"(c.v[72]), "+f"(c.v[73]), "+f"(c.v[74]), "+f"(c.v[75]), "+f"(c.v[76]), "+f"(c.v[77]), "+f"(c.v[78]), "+f"(c.v[79])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<160, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<160>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %85, 0;"
            "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, {%80,%81,%82,%83}, %84, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63]), "+f"(c.v[64]), "+f"(c.v[65]), "+f"(c.v[66]), "+f"(c.v[67]), "+f"(c.v[68]), "+f"(c.v[69]), "+f"(c.v[70]), "+f"(c.v[71]), "+f"(c.v[72]), "+f"(c.v[73]), "+f"(c.v[74]), "+f"(c.v[75]), "+f"(c.v[76]), "+f"(c.v[77]), "+f"(c.v[78]), "+f"(c.v[79])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<160>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %82, 0;"
            "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, %80, %81, p, 1, 1, %83, %84; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63]), "+f"(c.v[64]), "+f"(c.v[65]), "+f"(c.v[66]), "+f"(c.v[67]), "+f"(c.v[68]), "+f"(c.v[69]), "+f"(c.v[70]), "+f"(c.v[71]), "+f"(c.v[72]), "+f"(c.v[73]), "+f"(c.v[74]), "+f"(c.v[75]), "+f"(c.v[76]), "+f"(c.v[77]), "+f"(c.v[78]), "+f"(c.v[79])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<256, Type::f16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<256>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %133, 0;"
            "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63]), "+f"(c.v[64]), "+f"(c.v[65]), "+f"(c.v[66]), "+f"(c.v[67]), "+f"(c.v[68]), "+f"(c.v[69]), "+f"(c.v[70]), "+f"(c.v[71]), "+f"(c.v[72]), "+f"(c.v[73]), "+f"(c.v[74]), "+f"(c.v[75]), "+f"(c.v[76]), "+f"(c.v[77]), "+f"(c.v[78]), "+f"(c.v[79]), "+f"(c.v[80]), "+f"(c.v[81]), "+f"(c.v[82]), "+f"(c.v[83]), "+f"(c.v[84]), "+f"(c.v[85]), "+f"(c.v[86]), "+f"(c.v[87]), "+f"(c.v[88]), "+f"(c.v[89]), "+f"(c.v[90]), "+f"(c.v[91]), "+f"(c.v[92]), "+f"(c.v[93]), "+f"(c.v[94]), "+f"(c.v[95]), "+f"(c.v[96]), "+f"(c.v[97]), "+f"(c.v[98]), "+f"(c.v[99]), "+f"(c.v[100]), "+f"(c.v[101]), "+f"(c.v[102]), "+f"(c.v[103]), "+f"(c.v[104]), "+f"(c.v[105]), "+f"(c.v[106]), "+f"(c.v[107]), "+f"(c.v[108]), "+f"(c.v[109]), "+f"(c.v[110]), "+f"(c.v[111]), "+f"(c.v[112]), "+f"(c.v[113]), "+f"(c.v[114]), "+f"(c.v[115]), "+f"(c.v[116]), "+f"(c.v[117]), "+f"(c.v[118]), "+f"(c.v[119]), "+f"(c.v[120]), "+f"(c.v[121]), "+f"(c.v[122]), "+f"(c.v[123]), "+f"(c.v[124]), "+f"(c.v[125]), "+f"(c.v[126]), "+f"(c.v[127])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<256>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %130, 0;"
            "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, %131, %132; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63]), "+f"(c.v[64]), "+f"(c.v[65]), "+f"(c.v[66]), "+f"(c.v[67]), "+f"(c.v[68]), "+f"(c.v[69]), "+f"(c.v[70]), "+f"(c.v[71]), "+f"(c.v[72]), "+f"(c.v[73]), "+f"(c.v[74]), "+f"(c.v[75]), "+f"(c.v[76]), "+f"(c.v[77]), "+f"(c.v[78]), "+f"(c.v[79]), "+f"(c.v[80]), "+f"(c.v[81]), "+f"(c.v[82]), "+f"(c.v[83]), "+f"(c.v[84]), "+f"(c.v[85]), "+f"(c.v[86]), "+f"(c.v[87]), "+f"(c.v[88]), "+f"(c.v[89]), "+f"(c.v[90]), "+f"(c.v[91]), "+f"(c.v[92]), "+f"(c.v[93]), "+f"(c.v[94]), "+f"(c.v[95]), "+f"(c.v[96]), "+f"(c.v[97]), "+f"(c.v[98]), "+f"(c.v[99]), "+f"(c.v[100]), "+f"(c.v[101]), "+f"(c.v[102]), "+f"(c.v[103]), "+f"(c.v[104]), "+f"(c.v[105]), "+f"(c.v[106]), "+f"(c.v[107]), "+f"(c.v[108]), "+f"(c.v[109]), "+f"(c.v[110]), "+f"(c.v[111]), "+f"(c.v[112]), "+f"(c.v[113]), "+f"(c.v[114]), "+f"(c.v[115]), "+f"(c.v[116]), "+f"(c.v[117]), "+f"(c.v[118]), "+f"(c.v[119]), "+f"(c.v[120]), "+f"(c.v[121]), "+f"(c.v[122]), "+f"(c.v[123]), "+f"(c.v[124]), "+f"(c.v[125]), "+f"(c.v[126]), "+f"(c.v[127])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

template <> struct Wgmma<256, Type::bf16> {
    template <Accumulate M>
    __device__ __forceinline__ static void rs(const unsigned (&a)[4], SharedDescriptor b, Acc<256>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %133, 0;"
            "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132, p, 1, 1, 0; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63]), "+f"(c.v[64]), "+f"(c.v[65]), "+f"(c.v[66]), "+f"(c.v[67]), "+f"(c.v[68]), "+f"(c.v[69]), "+f"(c.v[70]), "+f"(c.v[71]), "+f"(c.v[72]), "+f"(c.v[73]), "+f"(c.v[74]), "+f"(c.v[75]), "+f"(c.v[76]), "+f"(c.v[77]), "+f"(c.v[78]), "+f"(c.v[79]), "+f"(c.v[80]), "+f"(c.v[81]), "+f"(c.v[82]), "+f"(c.v[83]), "+f"(c.v[84]), "+f"(c.v[85]), "+f"(c.v[86]), "+f"(c.v[87]), "+f"(c.v[88]), "+f"(c.v[89]), "+f"(c.v[90]), "+f"(c.v[91]), "+f"(c.v[92]), "+f"(c.v[93]), "+f"(c.v[94]), "+f"(c.v[95]), "+f"(c.v[96]), "+f"(c.v[97]), "+f"(c.v[98]), "+f"(c.v[99]), "+f"(c.v[100]), "+f"(c.v[101]), "+f"(c.v[102]), "+f"(c.v[103]), "+f"(c.v[104]), "+f"(c.v[105]), "+f"(c.v[106]), "+f"(c.v[107]), "+f"(c.v[108]), "+f"(c.v[109]), "+f"(c.v[110]), "+f"(c.v[111]), "+f"(c.v[112]), "+f"(c.v[113]), "+f"(c.v[114]), "+f"(c.v[115]), "+f"(c.v[116]), "+f"(c.v[117]), "+f"(c.v[118]), "+f"(c.v[119]), "+f"(c.v[120]), "+f"(c.v[121]), "+f"(c.v[122]), "+f"(c.v[123]), "+f"(c.v[124]), "+f"(c.v[125]), "+f"(c.v[126]), "+f"(c.v[127])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0)
            : "memory");
    }
    template <Accumulate M, int TransA = 0, int TransB = 0>
    __device__ __forceinline__ static void ss(SharedDescriptor a, SharedDescriptor b, Acc<256>& c) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %130, 0;"
            "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, %131, %132; }"
            : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7]), "+f"(c.v[8]), "+f"(c.v[9]), "+f"(c.v[10]), "+f"(c.v[11]), "+f"(c.v[12]), "+f"(c.v[13]), "+f"(c.v[14]), "+f"(c.v[15]), "+f"(c.v[16]), "+f"(c.v[17]), "+f"(c.v[18]), "+f"(c.v[19]), "+f"(c.v[20]), "+f"(c.v[21]), "+f"(c.v[22]), "+f"(c.v[23]), "+f"(c.v[24]), "+f"(c.v[25]), "+f"(c.v[26]), "+f"(c.v[27]), "+f"(c.v[28]), "+f"(c.v[29]), "+f"(c.v[30]), "+f"(c.v[31]), "+f"(c.v[32]), "+f"(c.v[33]), "+f"(c.v[34]), "+f"(c.v[35]), "+f"(c.v[36]), "+f"(c.v[37]), "+f"(c.v[38]), "+f"(c.v[39]), "+f"(c.v[40]), "+f"(c.v[41]), "+f"(c.v[42]), "+f"(c.v[43]), "+f"(c.v[44]), "+f"(c.v[45]), "+f"(c.v[46]), "+f"(c.v[47]), "+f"(c.v[48]), "+f"(c.v[49]), "+f"(c.v[50]), "+f"(c.v[51]), "+f"(c.v[52]), "+f"(c.v[53]), "+f"(c.v[54]), "+f"(c.v[55]), "+f"(c.v[56]), "+f"(c.v[57]), "+f"(c.v[58]), "+f"(c.v[59]), "+f"(c.v[60]), "+f"(c.v[61]), "+f"(c.v[62]), "+f"(c.v[63]), "+f"(c.v[64]), "+f"(c.v[65]), "+f"(c.v[66]), "+f"(c.v[67]), "+f"(c.v[68]), "+f"(c.v[69]), "+f"(c.v[70]), "+f"(c.v[71]), "+f"(c.v[72]), "+f"(c.v[73]), "+f"(c.v[74]), "+f"(c.v[75]), "+f"(c.v[76]), "+f"(c.v[77]), "+f"(c.v[78]), "+f"(c.v[79]), "+f"(c.v[80]), "+f"(c.v[81]), "+f"(c.v[82]), "+f"(c.v[83]), "+f"(c.v[84]), "+f"(c.v[85]), "+f"(c.v[86]), "+f"(c.v[87]), "+f"(c.v[88]), "+f"(c.v[89]), "+f"(c.v[90]), "+f"(c.v[91]), "+f"(c.v[92]), "+f"(c.v[93]), "+f"(c.v[94]), "+f"(c.v[95]), "+f"(c.v[96]), "+f"(c.v[97]), "+f"(c.v[98]), "+f"(c.v[99]), "+f"(c.v[100]), "+f"(c.v[101]), "+f"(c.v[102]), "+f"(c.v[103]), "+f"(c.v[104]), "+f"(c.v[105]), "+f"(c.v[106]), "+f"(c.v[107]), "+f"(c.v[108]), "+f"(c.v[109]), "+f"(c.v[110]), "+f"(c.v[111]), "+f"(c.v[112]), "+f"(c.v[113]), "+f"(c.v[114]), "+f"(c.v[115]), "+f"(c.v[116]), "+f"(c.v[117]), "+f"(c.v[118]), "+f"(c.v[119]), "+f"(c.v[120]), "+f"(c.v[121]), "+f"(c.v[122]), "+f"(c.v[123]), "+f"(c.v[124]), "+f"(c.v[125]), "+f"(c.v[126]), "+f"(c.v[127])
            : "l"(a.bits), "l"(b.bits), "n"(M == Accumulate::add ? 1 : 0), "n"(TransA), "n"(TransB)
            : "memory");
    }
};

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla::mma
