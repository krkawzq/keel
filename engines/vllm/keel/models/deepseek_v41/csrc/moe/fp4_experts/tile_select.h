#pragma once

// Interval table of the fused persistent decode experts: the registered variant name
// for a layer kind, parallel layout and CUDA Graph row capacity, or nullptr outside the Decode range. The MoE
// stage selection composes it with the Prefill table.

#include "moe/fp4_experts/contract.h"

#include <cstdint>

namespace deepseek_v41::kernels::sm90a::moe {

// Resident and latency decode instances cover at most this many rows.
inline constexpr int kFp4ResidentMaxCapacity = 8;

// Largest CUDA Graph row capacity the 8-row gather instances launch for: their virtual-expert table (experts +
// capacity * top_k / 8 entries, fp4_moe launch) holds kFp4GatherMaxVirtual entries (Cfg::kMaxV). Main layers:
// 854 rows, draft layers: 2391.
inline constexpr int kFp4GatherMaxVirtual = 1024;
constexpr std::uint32_t fp4_gather_max_capacity(LayerKind kind) {
    const int experts = kind == LayerKind::main ? LayerShape<LayerKind::main>::experts : LayerShape<LayerKind::draft>::experts;
    const int top_k = kind == LayerKind::main ? LayerShape<LayerKind::main>::top_k : LayerShape<LayerKind::draft>::top_k;
    return static_cast<std::uint32_t>(((kFp4GatherMaxVirtual - experts + 1) * 8 - 1) / top_k);
}

// FP4 MoE group per capacity (minimax over uniform and Zipf routing): the 8-row gather up to
// `g8`, the 16-row large-group form up to `g16`, the 32-row large-group form above.
// Above the b1 knee the bounds only matter when a prefill b1 variant is not available.
struct Fp4TileGroups {
    std::uint32_t g8, g16;
};
constexpr Fp4TileGroups fp4_tile_groups(LayerKind kind, int tp) {
    if (kind == LayerKind::main) return tp == 4 ? Fp4TileGroups{576, 960} : Fp4TileGroups{640, 1024};
    return tp == 4 ? Fp4TileGroups{448, 640} : Fp4TileGroups{448, 704};
}

// Largest CUDA Graph row capacity fp4_select serves. The large-group instances size their workspace from the
// capacity (no virtual-expert table).
constexpr std::uint32_t fp4_max_capacity(LayerKind) { return 8192; }

template <class C, bool Latency = false>
constexpr std::uint32_t fp4_capacity_limit(LayerKind kind) {
    if constexpr (Latency || !C::GATHER) {
        return kFp4ResidentMaxCapacity;
    } else if constexpr (C::LG) {
        return fp4_max_capacity(kind);
    } else {
        return fp4_gather_max_capacity(kind);
    }
}

template <class C, bool Latency = false>
constexpr bool fp4_supports_capacity(std::uint32_t capacity, LayerKind kind) {
    return capacity <= fp4_capacity_limit<C, Latency>(kind);
}

template <class C, bool Latency = false>
constexpr auto fp4_capacity_hook(LayerKind kind) {
    if (kind == LayerKind::main) {
        return +[](std::uint32_t capacity, const ParallelConfig&) {
            return fp4_supports_capacity<C, Latency>(capacity, LayerKind::main);
        };
    }
    return +[](std::uint32_t capacity, const ParallelConfig&) {
        return fp4_supports_capacity<C, Latency>(capacity, LayerKind::draft);
    };
}

const char* fp4_select(LayerKind kind, const ParallelConfig& parallel, std::uint32_t capacity);

}  // namespace deepseek_v41::kernels::sm90a::moe
