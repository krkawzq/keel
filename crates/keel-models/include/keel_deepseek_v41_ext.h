/*
 * Model vendor extension wire structs (Node -> Engine).
 *
 * Companion to keel_engine_ipc.h. All fields are little-endian with zero
 * implicit padding, matching Rust (`keel_models::deepseek_v41::wire`) and the Python
 * engine contract byte-for-byte.
 */

#ifndef KEEL_DEEPSEEK_V41_EXT_H
#define KEEL_DEEPSEEK_V41_EXT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A retry header precedes lookback + (cursor - start) little-endian u32 IDs. */
#define KEEL_DEEPSEEK_V41_RETRY_WINDOW_MAX_BYTES 608u
#define KEEL_DEEPSEEK_V41_RETRY_WINDOW_LAYOUT "<QII;u32[]:start,lookback,media,ids"
#define KEEL_DEEPSEEK_V41_RETRY_WINDOW_DIGEST "cee7c03485053fba9572ed71b1bd274efde12d3af254865fdfefb35dcfca6487"
typedef struct {
    uint64_t start;
    uint32_t lookback;
    uint32_t media;
} keel_deepseek_v41_retry_window_t;

/* Zero-byte Step capability markers, no payload or core layout change.
 * The default Late tail is 140. Only advertise depth two for asynchronous
 * prompt submission. Digest input is the feature name plus ":step:v1". */
#define KEEL_DEEPSEEK_V41_LATE_TAIL_128_FEATURE "vendor.keel.prefill_late_tail_128"
#define KEEL_DEEPSEEK_V41_PREFILL_DEPTH2_FEATURE "vendor.keel.prefill_depth2"

/* vendor.deepseek_v41.frontier_restore (scope=restore, direction=node_to_engine, singleton, required) */
#define KEEL_DEEPSEEK_V41_FRONTIER_RESTORE_VERSION 1u
#define KEEL_DEEPSEEK_V41_FRONTIER_RESTORE_BYTES 96u
#define KEEL_DEEPSEEK_V41_FRONTIER_RESTORE_LAYOUT \
    "<IIQQQQQQQQQQII:version,flags,source_position,restore_cursor,protected_end,late_from,early_begin,early_end,late_begin,late_end,draft_begin,draft_end,pending_c2_mask,selected_groups_mask"
#define KEEL_DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST \
    "40fdb8ad5718d81f09f4bc32b862dd77b54f431fcee2ef62bad70c75fbe01372"

/* Bitflags for keel_deepseek_v41_frontier_restore_v1_t.flags (all other bits must be zero) */
#define KEEL_DEEPSEEK_V41_FRONTIER_FLAG_IS_HANDOFF 1u          /* bit 0: same-request P/D continuation */
#define KEEL_DEEPSEEK_V41_FRONTIER_FLAG_HAS_PENDING_C2_MASK 2u /* bit 1: exact pending C2 proven at cursor */
#define KEEL_DEEPSEEK_V41_FRONTIER_FLAG_DROP_LATE_DRAFT 4u     /* bit 2: discard Late & Draft (N > 140) */
#define KEEL_DEEPSEEK_V41_FRONTIER_FLAG_HAS_PRIVATE_TAIL 8u    /* bit 3: restore_cursor > protected_end */
#define KEEL_DEEPSEEK_V41_FRONTIER_KNOWN_FLAGS 15u

/* Bitflags for keel_deepseek_v41_frontier_restore_v1_t.selected_groups_mask (all other bits zero) */
#define KEEL_DEEPSEEK_V41_FRONTIER_GROUP_EARLY 1u /* bit 0: Early SWA group (layers 0..20) */
#define KEEL_DEEPSEEK_V41_FRONTIER_GROUP_LATE 2u  /* bit 1: Late SWA group (layers 20..40) */
#define KEEL_DEEPSEEK_V41_FRONTIER_GROUP_DRAFT 4u /* bit 2: Draft SWA group (layers 40..43) */
#define KEEL_DEEPSEEK_V41_FRONTIER_KNOWN_GROUPS 7u

typedef struct {
    uint32_t version;              /* offset 0:  must be KEEL_DEEPSEEK_V41_FRONTIER_RESTORE_VERSION (1) */
    uint32_t flags;                /* offset 4:  KEEL_DEEPSEEK_V41_FRONTIER_FLAG_* */
    uint64_t source_position;      /* offset 8:  source snapshot position F */
    uint64_t restore_cursor;       /* offset 16: next input position C (== RestoreOp.cursor_c) */
    uint64_t protected_end;        /* offset 24: immutable full-page watermark R (== RestoreOp.protected_r) */
    uint64_t late_from;            /* offset 32: absolute Late/Draft start L = max(C, P - 140) */
    uint64_t early_begin;          /* offset 40: Early half-open valid begin */
    uint64_t early_end;            /* offset 48: Early half-open valid end */
    uint64_t late_begin;           /* offset 56: Late half-open valid begin */
    uint64_t late_end;             /* offset 64: Late half-open valid end */
    uint64_t draft_begin;          /* offset 72: Draft half-open valid begin */
    uint64_t draft_end;            /* offset 80: Draft half-open valid end */
    uint32_t pending_c2_mask;      /* offset 88: exact C2 source mask for an odd C, including handoff */
    uint32_t selected_groups_mask; /* offset 92: KEEL_DEEPSEEK_V41_FRONTIER_GROUP_* */
} keel_deepseek_v41_frontier_restore_v1_t;

/* vendor.deepseek_v41.prefill (scope=member, direction=node_to_engine, singleton, required) */
#define KEEL_DEEPSEEK_V41_PREFILL_BYTES 24u
#define KEEL_DEEPSEEK_V41_PREFILL_FLAG_LATE_FROM 1u
#define KEEL_DEEPSEEK_V41_PREFILL_FLAG_SEED_FROM 2u

typedef struct {
    uint32_t presence;  /* offset 0: bit 0 = late_from, bit 1 = seed_from */
    uint32_t reserved;  /* offset 4: must be 0 */
    uint64_t late_from; /* offset 8: absolute Late start L */
    uint64_t seed_from; /* offset 16: absolute DraftSeed start L */
} keel_deepseek_v41_prefill_t;

/* vendor.deepseek_v41.engram_lookback (scope=restore, direction=node_to_engine, singleton, required) */
#define KEEL_DEEPSEEK_V41_ENGRAM_LOOKBACK_BYTES 24u

typedef struct {
    uint64_t end;    /* offset 0:  == RestoreOp.cursor_c */
    uint32_t count;  /* offset 8:  min(end, 3) */
    uint32_t ids[3]; /* offset 12: oldest-to-newest lookback token IDs */
} keel_deepseek_v41_engram_lookback_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(keel_deepseek_v41_frontier_restore_v1_t) == 96u, "frontier_restore_v1 size");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, version) == 0u, "offset version");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, flags) == 4u, "offset flags");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, source_position) == 8u, "offset source_position");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, restore_cursor) == 16u, "offset restore_cursor");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, protected_end) == 24u, "offset protected_end");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, late_from) == 32u, "offset late_from");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, early_begin) == 40u, "offset early_begin");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, early_end) == 48u, "offset early_end");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, late_begin) == 56u, "offset late_begin");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, late_end) == 64u, "offset late_end");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, draft_begin) == 72u, "offset draft_begin");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, draft_end) == 80u, "offset draft_end");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, pending_c2_mask) == 88u, "offset pending_c2_mask");
_Static_assert(offsetof(keel_deepseek_v41_frontier_restore_v1_t, selected_groups_mask) == 92u, "offset selected_groups_mask");
_Static_assert(sizeof(keel_deepseek_v41_prefill_t) == 24u, "prefill size");
_Static_assert(sizeof(keel_deepseek_v41_retry_window_t) == 16u, "retry_window header size");
_Static_assert(offsetof(keel_deepseek_v41_retry_window_t, media) == 12u, "retry_window media offset");
_Static_assert(sizeof(keel_deepseek_v41_engram_lookback_t) == 24u, "engram_lookback size");
#endif

#ifdef __cplusplus
}
#endif

#endif /* KEEL_DEEPSEEK_V41_EXT_H */
