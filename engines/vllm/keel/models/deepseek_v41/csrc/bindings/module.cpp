// PyTorch extension entrypoint registering `torch.ops.keel_deepseek_v41.*`.

#include "common/keel_deepseek_v41_contract.h"

#include <Python.h>
#include <torch/library.h>

TORCH_LIBRARY(keel_deepseek_v41, m) {
#ifdef KEEL_DEEPSEEK_V41_ENABLE_MLA
    keel_deepseek_v41::register_mla_ops(m);
#endif
#ifdef KEEL_DEEPSEEK_V41_ENABLE_KV
    keel_deepseek_v41::register_kv_ops(m);
#endif
#ifdef KEEL_DEEPSEEK_V41_ENABLE_SPEC
    keel_deepseek_v41::register_spec_ops(m);
#endif
#ifdef KEEL_DEEPSEEK_V41_ENABLE_MHC
    keel_deepseek_v41::register_mhc_ops(m);
#endif
#ifdef KEEL_DEEPSEEK_V41_ENABLE_INDEXER
    keel_deepseek_v41::register_indexer_ops(m);
#endif
#ifdef KEEL_DEEPSEEK_V41_ENABLE_MOE
    keel_deepseek_v41::register_moe_ops(m);
#endif
#ifdef KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ
    keel_deepseek_v41::register_attn_proj_ops(m);
#endif
#ifdef KEEL_DEEPSEEK_V41_ENABLE_LM_HEAD
    keel_deepseek_v41::register_lm_head_ops(m);
#endif
}

// Minimal Python C-API module init so `import vllm.keel.models.deepseek_v41._C`
// (or `torch.ops.load_library(...)`) loads the shared library cleanly.
extern "C" {
static struct PyModuleDef kKeelDeepSeekV41ModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_C",
    "Keel DeepSeek V4.1 SM90a custom CUDA operators",
    -1,
    nullptr,
};

PyMODINIT_FUNC PyInit__C(void) {
    return PyModule_Create(&kKeelDeepSeekV41ModuleDef);
}
}
