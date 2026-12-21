#include "keel_engine_ipc.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    /* The generated header checks all core sizes and offsets at compile time. */
    if (KEEL_ENGINE_PROTOCOL_VERSION != 1u) return 1;
    if (KEEL_CTRL_HDR_BYTES != 24u) return 2;
    if (sizeof(keel_ctrl_hdr_t) != 24u) return 3;
    if (sizeof(keel_shm_hdr_t) != 576u) return 4;
    if (sizeof(keel_ext_hdr_t) != 8u) return 5;
    if (sizeof(keel_gen_spec_hdr_t) != 48u) return 6;
    if (strlen(KEEL_CORE_SCHEMA_DIGEST) != 64u) return 7;
    if (sizeof(keel_std_constraint_hdr_t) != 32u) return 8;
    if (sizeof(keel_std_control_gate_hdr_t) != 8u) return 9;
    if (sizeof(keel_std_control_gate_edge_t) != 4u) return 10;
    if (sizeof(keel_step_hdr_t) != 48 || offsetof(keel_step_hdr_t, has_verify_width) != 28 ||
        offsetof(keel_step_hdr_t, verify_width) != 30) return 11;
    if (sizeof(keel_aux_item_result_t) != 40 || offsetof(keel_aux_item_result_t, flags) != 17 ||
        offsetof(keel_aux_item_result_t, valid_bytes) != 32) return 12;
    if (sizeof(keel_custom_constraint_t) != 40) return 13;
    printf(
        "C11_LAYOUT_OK ctrl=%zu shm=%zu ext=%zu gen=%zu digest=%s\n",
        sizeof(keel_ctrl_hdr_t),
        sizeof(keel_shm_hdr_t),
        sizeof(keel_ext_hdr_t),
        sizeof(keel_gen_spec_hdr_t),
        KEEL_CORE_SCHEMA_DIGEST
    );
    return 0;
}
