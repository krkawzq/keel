// Scatter (contiguous buffer -> paged tensors) and gather (the reverse).
//
// The paged side is a list of tensors, each `base + page * stride` for the
// pages of its page list, `page_len` bytes per page; their pages laid end to
// end form one logical byte stream. A launch moves the stream range
// [byte_lo, byte_hi) between the tensors and `buf`, where `buf` holds byte
// `byte_lo` at offset 0.
//
// Work is cut into items: a page, or a piece of at most `piece_len` bytes of a
// large page, so that big and small pages both spread over the warps. Items
// are numbered in stream order and each warp copies one item at a time; the
// host passes the item range covering [byte_lo, byte_hi) and the kernel clips
// the first and last items to it. The grid is capped by the host so that a
// transfer leaves most SMs to concurrent model kernels.

#include <stdint.h>

// Must match `TensorDesc` in src/plan.rs.
struct TensorDesc {
    uint64_t base;
    uint64_t stride;
    uint64_t page_len;
    uint64_t piece_len;
    uint64_t byte_start;  // stream offset of the tensor's first byte
    uint64_t item_start;  // number of the tensor's first item
    uint64_t item_end;
    uint32_t pages_off;   // index of the tensor's page list in `pages`
    uint32_t pieces_per_page;
};

constexpr unsigned kWarp = 32;

template <typename T>
__device__ __forceinline__ void copy_words(T* __restrict__ d, const T* __restrict__ s, uint64_t n, unsigned lane) {
    uint64_t i = lane;
    // Four independent loads in flight per thread before the stores.
    for (; i + 3 * kWarp < n; i += 4 * kWarp) {
        T a = s[i];
        T b = s[i + kWarp];
        T c = s[i + 2 * kWarp];
        T e = s[i + 3 * kWarp];
        d[i] = a;
        d[i + kWarp] = b;
        d[i + 2 * kWarp] = c;
        d[i + 3 * kWarp] = e;
    }
    for (; i < n; i += kWarp) {
        d[i] = s[i];
    }
}

// Copies n bytes with the warp, using the widest word both pointers can share
// after a short byte head.
__device__ __forceinline__ void warp_copy(char* d, const char* s, uint64_t n, unsigned lane) {
    uint64_t sa = reinterpret_cast<uint64_t>(s);
    uint64_t da = reinterpret_cast<uint64_t>(d);
    uint64_t x = sa ^ da;
    uint64_t w = (x & 15) == 0 ? 16 : (x & 7) == 0 ? 8 : (x & 3) == 0 ? 4 : 1;
    uint64_t head = (w - (sa & (w - 1))) & (w - 1);
    if (head > n) {
        head = n;
    }
    if (w == 1) {
        head = n;
    }
    for (uint64_t i = lane; i < head; i += kWarp) {
        d[i] = s[i];
    }
    s += head;
    d += head;
    n -= head;
    uint64_t words = n / w;
    switch (w) {
        case 16:
            copy_words(reinterpret_cast<uint4*>(d), reinterpret_cast<const uint4*>(s), words, lane);
            break;
        case 8:
            copy_words(reinterpret_cast<uint2*>(d), reinterpret_cast<const uint2*>(s), words, lane);
            break;
        case 4:
            copy_words(reinterpret_cast<uint32_t*>(d), reinterpret_cast<const uint32_t*>(s), words, lane);
            break;
        default:
            break;
    }
    for (uint64_t i = words * w + lane; i < n; i += kWarp) {
        d[i] = s[i];
    }
}

template <bool kScatter, bool kPaired = false>
__device__ __forceinline__ void paged_copy(const TensorDesc* __restrict__ tensors, uint32_t ntensors, const uint32_t* __restrict__ pages,
                                           uint64_t item_lo, uint64_t item_hi, uint64_t byte_lo, uint64_t byte_hi, uint64_t buf) {
    unsigned lane = threadIdx.x % kWarp;
    uint64_t warps_per_block = blockDim.x / kWarp;
    uint64_t step = gridDim.x * warps_per_block;
    uint64_t g = item_lo + blockIdx.x * warps_per_block + threadIdx.x / kWarp;
    if (g >= item_hi) {
        return;
    }
    // First tensor by binary search; afterwards items only grow, so a forward
    // scan from the previous tensor is enough.
    const uint32_t sources = kPaired ? ntensors / 2 : ntensors;
    uint32_t lo = 0, hi = sources;
    while (hi - lo > 1) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (tensors[mid].item_start <= g) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    uint32_t t = lo;
    for (; g < item_hi; g += step) {
        while (g >= tensors[t].item_end) {
            ++t;
        }
        const TensorDesc& td = tensors[t];
        uint64_t k = g - td.item_start;
        uint64_t page_idx = k / td.pieces_per_page;
        uint64_t within = (k - page_idx * td.pieces_per_page) * td.piece_len;
        uint64_t len = td.page_len - within;
        if (len > td.piece_len) {
            len = td.piece_len;
        }
        uint64_t pos = td.byte_start + page_idx * td.page_len + within;
        uint64_t s = pos > byte_lo ? pos : byte_lo;
        uint64_t e = pos + len < byte_hi ? pos + len : byte_hi;
        if (s >= e) {
            continue;
        }
        uint64_t page = pages[td.pages_off + page_idx];
        char* paged = reinterpret_cast<char*>(td.base + page * td.stride + within + (s - pos));
        if constexpr (kPaired) {
            // Both halves have identical item geometry. The destination
            // uses its own base, stride and page index in the shared table.
            const TensorDesc& dst = tensors[sources + t];
            uint64_t out_page = pages[dst.pages_off + page_idx];
            char* out = reinterpret_cast<char*>(dst.base + out_page * dst.stride + within + (s - pos));
            warp_copy(out, paged, e - s, lane);
        } else {
            char* flat = reinterpret_cast<char*>(buf + (s - byte_lo));
            if (kScatter) {
                warp_copy(paged, flat, e - s, lane);
            } else {
                warp_copy(flat, paged, e - s, lane);
            }
        }
    }
}

extern "C" __global__ void keel_scatter(const TensorDesc* tensors, uint32_t ntensors, const uint32_t* pages, uint64_t item_lo, uint64_t item_hi,
                                        uint64_t byte_lo, uint64_t byte_hi, uint64_t src) {
    paged_copy<true>(tensors, ntensors, pages, item_lo, item_hi, byte_lo, byte_hi, src);
}

extern "C" __global__ void keel_gather(const TensorDesc* tensors, uint32_t ntensors, const uint32_t* pages, uint64_t item_lo, uint64_t item_hi,
                                       uint64_t byte_lo, uint64_t byte_hi, uint64_t dst) {
    paged_copy<false>(tensors, ntensors, pages, item_lo, item_hi, byte_lo, byte_hi, dst);
}

extern "C" __global__ void keel_copy_pages(const TensorDesc* tensors, uint32_t ntensors, const uint32_t* pages, uint64_t item_lo, uint64_t item_hi,
                                           uint64_t byte_lo, uint64_t byte_hi, uint64_t) {
    paged_copy<false, true>(tensors, ntensors, pages, item_lo, item_hi, byte_lo, byte_hi, 0);
}

// Holds the stream for about `cycles` SM clock cycles with a single thread,
// standing in for engine work in tests and benchmarks.
extern "C" __global__ void keel_spin(uint64_t cycles) {
    long long start = clock64();
    while (static_cast<uint64_t>(clock64() - start) < cycles) {
    }
}
