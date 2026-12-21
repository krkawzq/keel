cmake_minimum_required(VERSION 3.24)

# ------------------------------------------------------------------------------
# Sub-module Build Options
# ------------------------------------------------------------------------------
option(KEEL_DEEPSEEK_V41_ENABLE_MLA       "Build SM90a Sparse MLA operators"               ON)
option(KEEL_DEEPSEEK_V41_ENABLE_KV        "Build SM90a KV write/commit/step-state ops"     ON)
option(KEEL_DEEPSEEK_V41_ENABLE_SPEC      "Build SM90a Spec/HX sampling & draft ops"       ON)
option(KEEL_DEEPSEEK_V41_ENABLE_MHC       "Build SM90a mHC local/NVLink operators"         ON)
option(KEEL_DEEPSEEK_V41_ENABLE_INDEXER   "Build SM90a Lightning Indexer operators"        ON)
option(KEEL_DEEPSEEK_V41_ENABLE_MOE       "Build SM90a Router, SharedMLP & FP4 MoE ops"    ON)
option(KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ "Build SM90a fused FP8 attention projection ops" ON)
option(KEEL_DEEPSEEK_V41_ENABLE_LM_HEAD   "Build SM90a LM head & DSpark edge operators"    ON)
option(KEEL_DEEPSEEK_V41_ENABLE_ENGRAM    "Build SM90a Engram Record272 & async ops"       ON)

# SPEC uses the LM head's row-max cache even when logits are caller-provided.
if(KEEL_DEEPSEEK_V41_ENABLE_SPEC AND NOT KEEL_DEEPSEEK_V41_ENABLE_LM_HEAD)
    message(FATAL_ERROR
        "KEEL_DEEPSEEK_V41_ENABLE_SPEC requires KEEL_DEEPSEEK_V41_ENABLE_LM_HEAD for row-max "
        "lookup and invalidation. Enable LM_HEAD or disable SPEC.")
endif()

if(NOT (KEEL_DEEPSEEK_V41_ENABLE_MLA OR KEEL_DEEPSEEK_V41_ENABLE_KV OR KEEL_DEEPSEEK_V41_ENABLE_SPEC
        OR KEEL_DEEPSEEK_V41_ENABLE_MHC OR KEEL_DEEPSEEK_V41_ENABLE_INDEXER OR KEEL_DEEPSEEK_V41_ENABLE_MOE
        OR KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ OR KEEL_DEEPSEEK_V41_ENABLE_LM_HEAD OR KEEL_DEEPSEEK_V41_ENABLE_ENGRAM))
    message(FATAL_ERROR "Enable at least one KEEL_DEEPSEEK_V41_ENABLE_* operator module.")
endif()

project(keel_deepseek_v41_csrc LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target Hopper sm_90a explicitly so Torch does not inject plain sm_90.
set(TORCH_CUDA_ARCH_LIST "9.0a" CACHE STRING "CUDA arch list for Torch" FORCE)
unset(CMAKE_CUDA_ARCHITECTURES CACHE)
unset(CMAKE_CUDA_ARCHITECTURES)

find_package(CUDAToolkit REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
# Use the shared targets exported by PyTorch. The extension needs the C++
# frontend headers and CUDA runtime, without the optional profiler archive.
find_package(Caffe2 CONFIG REQUIRED)
get_target_property(TORCH_INCLUDES c10 INTERFACE_INCLUDE_DIRECTORIES)
set(CMAKE_CUDA_ARCHITECTURES OFF)

# Ensure no plain sm_90 gencode leaks from Torch's global CUDA flags.
string(REPLACE "-gencode arch=compute_90,code=sm_90" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
string(REPLACE "-gencode=arch=compute_90,code=sm_90" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")

set(KEEL_DEEPSEEK_V41_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH
    "Directory where the compiled _C shared library is written")

set(KEEL_DEEPSEEK_V41_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/bindings/module.cpp"
)
set(KEEL_DEEPSEEK_V41_INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
set(KEEL_DEEPSEEK_V41_DEFS "")

# ------------------------------------------------------------------------------
# Sparse MLA (SM90a RowsS16, SwapS16, SwapMR, SwapRD, views, topk pack)
# ------------------------------------------------------------------------------
if(KEEL_DEEPSEEK_V41_ENABLE_MLA)
    list(APPEND KEEL_DEEPSEEK_V41_DEFS
        KEEL_DEEPSEEK_V41_ENABLE_MLA=1
        DEEPSEEK_V41_SPARSE_MLA_DISPATCH_S16_SPLIT=1
        DEEPSEEK_V41_SPARSE_MLA_DISPATCH_ROWS=1
        DEEPSEEK_V41_SWAP_S16_MAPPED_DECODE=1
    )
    list(APPEND KEEL_DEEPSEEK_V41_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/mla")
    list(APPEND KEEL_DEEPSEEK_V41_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/bindings/mla.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/mla_views.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/pack_topk.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_prefill.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_rows_dispatch.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_rows_h16_b1.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_rows_h8_b1_quant.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_rows_h8_b1_raw.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_shadow.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_swap_mr.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_swap_mr_long.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_swap_rd_h16_f16.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_swap_rd_h8_f16.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_swap_s16_split_h16_f16.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mla/sparse_mla_swap_s16_split_h8_f16.cu"
    )
endif()

# ------------------------------------------------------------------------------
# KV Cache & Step-State Operations (SWA MXFP8, NVFP4 B1, host-pack)
# ------------------------------------------------------------------------------
if(KEEL_DEEPSEEK_V41_ENABLE_KV)
    list(APPEND KEEL_DEEPSEEK_V41_DEFS KEEL_DEEPSEEK_V41_ENABLE_KV=1)
    list(APPEND KEEL_DEEPSEEK_V41_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/kv_ops")
    list(APPEND KEEL_DEEPSEEK_V41_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/bindings/kv.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/kv_ops/host_pack.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/kv_ops/kv_ops.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/kv_ops/step_state_ops.cu"
    )
endif()

# ------------------------------------------------------------------------------
# Speculative Decoding (Sampling, Markov Draft, Head Exchange)
# ------------------------------------------------------------------------------
if(KEEL_DEEPSEEK_V41_ENABLE_SPEC)
    list(APPEND KEEL_DEEPSEEK_V41_DEFS KEEL_DEEPSEEK_V41_ENABLE_SPEC=1)
    list(APPEND KEEL_DEEPSEEK_V41_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/spec")
    list(APPEND KEEL_DEEPSEEK_V41_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/bindings/spec.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/spec/constraint_rollout.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/spec/sample_exchange.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/spec/sample_filtered.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/spec/sample_kernels.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/spec/sample_markov.cu"
    )
endif()

# ------------------------------------------------------------------------------
# Multi-Head Hyper-Connection (mHC Local Mixes, NVLink Oneshot & Exchange)
# ------------------------------------------------------------------------------
if(KEEL_DEEPSEEK_V41_ENABLE_MHC)
    list(APPEND KEEL_DEEPSEEK_V41_DEFS KEEL_DEEPSEEK_V41_ENABLE_MHC=1)
    list(APPEND KEEL_DEEPSEEK_V41_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/mhc")
    list(APPEND KEEL_DEEPSEEK_V41_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/bindings/mhc.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/mhc/mhc_comm_context.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mhc/mhc_local_kernels.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mhc/mhc_peer_memory.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mhc/mhc_tp_exchange.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mhc/mhc_tp_oneshot.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/mhc/p2p_dma_allgather.cu"
    )
endif()

# ------------------------------------------------------------------------------
# Lightning Indexer (Quant, Full-Scan MR5/TMA/Prefill G32, C1 Rescore, TP)
# ------------------------------------------------------------------------------
if(KEEL_DEEPSEEK_V41_ENABLE_INDEXER)
    list(APPEND KEEL_DEEPSEEK_V41_DEFS KEEL_DEEPSEEK_V41_ENABLE_INDEXER=1)
    list(APPEND KEEL_DEEPSEEK_V41_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/indexer")
    list(APPEND KEEL_DEEPSEEK_V41_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/bindings/indexer.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/indexer/indexer_c1_rescore.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/indexer/indexer_c1_rescore_4wg.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/indexer/indexer_full_scan.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/indexer/indexer_full_scan_mr5.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/indexer/indexer_full_scan_prefill.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/indexer/indexer_full_scan_tma.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/indexer/indexer_mxfp4_quant.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/indexer/indexer_proj.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/indexer/indexer_tp_exchange.cu"
    )
endif()

# ------------------------------------------------------------------------------
# Mixture of Experts (Router, Combine, SharedMLP, Native FP4 B1 Experts)
# ------------------------------------------------------------------------------
if(KEEL_DEEPSEEK_V41_ENABLE_MOE)
    list(APPEND KEEL_DEEPSEEK_V41_DEFS KEEL_DEEPSEEK_V41_ENABLE_MOE=1)
    list(APPEND KEEL_DEEPSEEK_V41_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/moe")
    list(APPEND KEEL_DEEPSEEK_V41_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/bindings/moe.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/moe/combine.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/moe/fp4_moe_dispatch.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/moe/fp4_moe_high_t.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/moe/fp4_moe_low_lat.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/moe/fp4_moe_pack.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/moe/router.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/moe/shared_mlp.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/moe/shared_mlp_tc.cu"
    )
endif()

# ------------------------------------------------------------------------------
# Dense Attention Projections (DualNorm+WQA/WKV, WQB+RoPE, WO_A/WO_B)
# ------------------------------------------------------------------------------
if(KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ)
    list(APPEND KEEL_DEEPSEEK_V41_DEFS KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ=1)
    list(APPEND KEEL_DEEPSEEK_V41_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/attn_proj")
    list(APPEND KEEL_DEEPSEEK_V41_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/bindings/attn_proj.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/attn_proj/attn_proj_k5.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/attn_proj/attn_proj_wo.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/attn_proj/attn_proj_wqb.cu"
    )
endif()

# ------------------------------------------------------------------------------
# LM Head & DSpark Edge Operations
# ------------------------------------------------------------------------------
if(KEEL_DEEPSEEK_V41_ENABLE_LM_HEAD)
    list(APPEND KEEL_DEEPSEEK_V41_DEFS KEEL_DEEPSEEK_V41_ENABLE_LM_HEAD=1)
    list(APPEND KEEL_DEEPSEEK_V41_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/lm_head")
    list(APPEND KEEL_DEEPSEEK_V41_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/bindings/lm_head.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/lm_head/edge_ops.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/lm_head/lm_head.cu"
    )
endif()

# ------------------------------------------------------------------------------
# Engram Zero-Bubble Record272 Lookup, Pinned Dequant & Streaming WKV GEMV
# ------------------------------------------------------------------------------
if(KEEL_DEEPSEEK_V41_ENABLE_ENGRAM)
    list(APPEND KEEL_DEEPSEEK_V41_DEFS KEEL_DEEPSEEK_V41_ENABLE_ENGRAM=1)
    list(APPEND KEEL_DEEPSEEK_V41_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/engram")
    list(APPEND KEEL_DEEPSEEK_V41_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/bindings/engram.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engram/record272_lookup.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engram/engram_kernels.cu"
    )
endif()

# ------------------------------------------------------------------------------
# Target Definition
# ------------------------------------------------------------------------------
add_library(_C MODULE ${KEEL_DEEPSEEK_V41_SOURCES})
set_target_properties(_C PROPERTIES
    PREFIX ""
    SUFFIX ".so"
    POSITION_INDEPENDENT_CODE ON
    # Torch and the launcher supply the runtime search paths on the target host.
    SKIP_BUILD_RPATH ON
    CUDA_ARCHITECTURES OFF
    LIBRARY_OUTPUT_DIRECTORY "${KEEL_DEEPSEEK_V41_OUTPUT_DIR}"
)

target_include_directories(_C PRIVATE ${KEEL_DEEPSEEK_V41_INCLUDE_DIRS})
target_include_directories(_C SYSTEM PRIVATE "${TORCH_INCLUDES}/torch/csrc/api/include")
target_compile_definitions(_C PRIVATE ${KEEL_DEEPSEEK_V41_DEFS})

target_compile_options(_C PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -std=c++20 -fPIC>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -std=c++20 -gencode=arch=compute_90a,code=sm_90a --expt-relaxed-constexpr -lineinfo -Xcompiler=-fPIC>
)

target_link_libraries(_C PRIVATE
    torch_library c10_cuda
    Python3::Module
    CUDA::cudart
    CUDA::cuda_driver
)
