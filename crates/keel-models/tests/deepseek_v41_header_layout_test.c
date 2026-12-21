#include "keel_deepseek_v41_ext.h"
#include <string.h>

int main(void) {
    if (sizeof(keel_deepseek_v41_frontier_restore_v1_t) != KEEL_DEEPSEEK_V41_FRONTIER_RESTORE_BYTES) return 1;
    if (sizeof(keel_deepseek_v41_prefill_t) != KEEL_DEEPSEEK_V41_PREFILL_BYTES) return 2;
    if (sizeof(keel_deepseek_v41_engram_lookback_t) != KEEL_DEEPSEEK_V41_ENGRAM_LOOKBACK_BYTES) return 3;
    if (strlen(KEEL_DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST) != 64u) return 4;
    if (strlen(KEEL_DEEPSEEK_V41_RETRY_WINDOW_DIGEST) != 64u) return 5;
    return 0;
}
