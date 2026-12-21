/*
 * C11 atomic, adaptive spin-wait, and Linux futex helpers for Keel IPC.
 *
 * Mirrors Rust `AtomicU64` with `Ordering::SeqCst` so Python and Rust
 * processes synchronize ring cursors and eventfd wake flags without races.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <stdatomic.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
static inline void keel_cpu_pause(void) { _mm_pause(); }
#elif defined(__aarch64__) || defined(__arm__)
static inline void keel_cpu_pause(void) { __asm__ __volatile__("yield" ::: "memory"); }
#else
static inline void keel_cpu_pause(void) { atomic_signal_fence(memory_order_seq_cst); }
#endif

static inline uint64_t keel_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t keel_atomic_load_u64(const void *ptr) {
    return atomic_load_explicit((const _Atomic uint64_t *)ptr, memory_order_seq_cst);
}

uint64_t keel_atomic_load_acquire_u64(const void *ptr) {
    return atomic_load_explicit((const _Atomic uint64_t *)ptr, memory_order_acquire);
}

void keel_atomic_store_u64(void *ptr, uint64_t val) {
    atomic_store_explicit((_Atomic uint64_t *)ptr, val, memory_order_seq_cst);
}

void keel_atomic_store_release_u64(void *ptr, uint64_t val) {
    atomic_store_explicit((_Atomic uint64_t *)ptr, val, memory_order_release);
}

uint64_t keel_atomic_exchange_u64(void *ptr, uint64_t val) {
    return atomic_exchange_explicit((_Atomic uint64_t *)ptr, val, memory_order_seq_cst);
}

/*
 * Dekker-safe wake check: after a seq_cst cursor store, load WAIT with seq_cst
 * first so the common active case (WAIT == 0) stays in shared cache state without
 * issuing an exclusive LOCK XCHG RFO across cores.
 */
uint64_t keel_atomic_clear_if_nonzero_u64(void *ptr) {
    _Atomic uint64_t *p = (_Atomic uint64_t *)ptr;
    if (atomic_load_explicit(p, memory_order_seq_cst) == 0) {
        return 0;
    }
    return atomic_exchange_explicit(p, 0, memory_order_seq_cst);
}

uint32_t keel_atomic_load_u32(const void *ptr) {
    return atomic_load_explicit((const _Atomic uint32_t *)ptr, memory_order_seq_cst);
}

void keel_atomic_store_u32(void *ptr, uint32_t val) {
    atomic_store_explicit((_Atomic uint32_t *)ptr, val, memory_order_seq_cst);
}

uint32_t keel_atomic_fetch_add_u32(void *ptr, uint32_t delta) {
    return atomic_fetch_add_explicit((_Atomic uint32_t *)ptr, delta, memory_order_seq_cst);
}

void keel_atomic_fence_acquire(void) {
    atomic_thread_fence(memory_order_acquire);
}

void keel_atomic_fence_release(void) {
    atomic_thread_fence(memory_order_release);
}

/*
 * Spin with CPU pause until `*ptr != expected_eq` or `timeout_us` elapses.
 * Returns the latest observed value.
 */
uint64_t keel_atomic_spin_wait_ne_u64(
    const void *ptr,
    uint64_t expected_eq,
    uint64_t timeout_us
) {
    const _Atomic uint64_t *p = (const _Atomic uint64_t *)ptr;
    uint64_t v = atomic_load_explicit(p, memory_order_acquire);
    if (v != expected_eq || timeout_us == 0) {
        return v;
    }
    uint64_t deadline_ns = keel_monotonic_ns() + timeout_us * 1000ULL;
    for (;;) {
        for (int i = 0; i < 64; ++i) {
            keel_cpu_pause();
            v = atomic_load_explicit(p, memory_order_acquire);
            if (v != expected_eq) {
                return v;
            }
        }
        if (keel_monotonic_ns() >= deadline_ns) {
            return atomic_load_explicit(p, memory_order_acquire);
        }
    }
}

/*
 * Spin with CPU pause until `*ptr >= target` or `timeout_us` elapses.
 * Returns the latest observed value.
 */
uint64_t keel_atomic_spin_wait_ge_u64(
    const void *ptr,
    uint64_t target,
    uint64_t timeout_us
) {
    const _Atomic uint64_t *p = (const _Atomic uint64_t *)ptr;
    uint64_t v = atomic_load_explicit(p, memory_order_acquire);
    if (v >= target || timeout_us == 0) {
        return v;
    }
    uint64_t deadline_ns = keel_monotonic_ns() + timeout_us * 1000ULL;
    for (;;) {
        for (int i = 0; i < 64; ++i) {
            keel_cpu_pause();
            v = atomic_load_explicit(p, memory_order_acquire);
            if (v >= target) {
                return v;
            }
        }
        if (keel_monotonic_ns() >= deadline_ns) {
            return atomic_load_explicit(p, memory_order_acquire);
        }
    }
}

int keel_futex_wait_u32(void *ptr, uint32_t expected, uint64_t timeout_us) {
    struct timespec ts;
    struct timespec *pts = NULL;
    if (timeout_us > 0) {
        ts.tv_sec = (time_t)(timeout_us / 1000000ULL);
        ts.tv_nsec = (long)((timeout_us % 1000000ULL) * 1000ULL);
        pts = &ts;
    }
    long rc = syscall(SYS_futex, ptr, FUTEX_WAIT, expected, pts, NULL, 0);
    if (rc == 0) {
        return 0;
    }
    return -errno;
}

int keel_futex_wake_u32(void *ptr, int count) {
    int n = count <= 0 ? INT_MAX : count;
    long rc = syscall(SYS_futex, ptr, FUTEX_WAKE, n, NULL, NULL, 0);
    if (rc >= 0) {
        return (int)rc;
    }
    return -errno;
}
