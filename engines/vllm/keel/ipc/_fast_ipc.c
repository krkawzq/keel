/*
 * CPython C extension accelerating Keel engine contract hot-path IPC:
 *   1. Lock-free SHM SPSC ring push/pop/spin (Dekker-safe wait check)
 *   2. Single-Writer Multi-Reader (SWMR) SHM TP broadcast & futex/spin synchronization
 *   3. Zero-copy binary codec matching schema/core_v1.json and include/keel_engine_ipc.h:
 *      - Unified 8-byte aligned extension envelope (iter_ext_records)
 *      - StepSubmit (Tag 1) & StepDone (Tag 2) with SlotRef, 5 SlotOps, WriteReceipt, scores
 *      - AuxDone (Tag 10) with per-item cursor flags and valid byte ranges
 *      - Fixed-size hot-path commands/events (RequestCancel, Credit, AuxCancel, Pressure)
 *      - Direct ring_try_push_step_done and TP SHM decode/publish helpers
 */

#define _GNU_SOURCE
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
static inline void cpu_pause(void) { _mm_pause(); }
#elif defined(__aarch64__) || defined(__arm__)
static inline void cpu_pause(void) { __asm__ __volatile__("yield" ::: "memory"); }
#else
static inline void cpu_pause(void) { atomic_signal_fence(memory_order_seq_cst); }
#endif

static inline uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline int futex_wait_u32_impl(void *ptr, uint32_t expected, uint64_t timeout_us) {
    struct timespec ts;
    struct timespec *pts = NULL;
    if (timeout_us > 0) {
        ts.tv_sec = (time_t)(timeout_us / 1000000ULL);
        ts.tv_nsec = (long)((timeout_us % 1000000ULL) * 1000ULL);
        pts = &ts;
    }
    long rc = syscall(SYS_futex, ptr, FUTEX_WAIT, expected, pts, NULL, 0);
    return (rc == 0) ? 0 : -errno;
}

static inline int futex_wake_u32_impl(void *ptr, int count) {
    int n = (count <= 0) ? INT_MAX : count;
    long rc = syscall(SYS_futex, ptr, FUTEX_WAKE, n, NULL, NULL, 0);
    return (rc >= 0) ? (int)rc : -errno;
}

static inline uint16_t rd_u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline int32_t  rd_i32(const uint8_t *p) { int32_t v;  memcpy(&v, p, 4); return v; }
static inline uint64_t rd_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline float    rd_f32(const uint8_t *p) { float v;    memcpy(&v, p, 4); return v; }

static inline void wr_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static inline void wr_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void wr_i32(uint8_t *p, int32_t v)  { memcpy(p, &v, 4); }
static inline void wr_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static inline void wr_f32(uint8_t *p, float v)    { memcpy(p, &v, 4); }

static inline uint64_t align_up_8(uint64_t v) {
    return (v + 7ULL) & ~7ULL;
}

static inline int all_zero(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != 0) return 0;
    }
    return 1;
}

/* =========================================================================
 * Part 1: SHM SPSC Ring hot-path operations
 * ========================================================================= */

#define CTL_HEAD       0
#define CTL_TAIL       64
#define CTL_DATA_WAIT  128
#define CTL_SPACE_WAIT 192
#define REC_HDR_SIZE   8ULL
#define TAG_PADDING    0U
#define TAG_STEP_SUBMIT 1U
#define TAG_STEP_DONE   2U

static inline uint64_t pack_rec_hdr(uint32_t total, uint16_t tag, uint16_t flags) {
    return (uint64_t)total | ((uint64_t)tag << 32) | ((uint64_t)flags << 48);
}

static inline int clear_if_nonzero_u64(_Atomic uint64_t *p) {
    if (atomic_load_explicit(p, memory_order_seq_cst) == 0) {
        return 0;
    }
    return atomic_exchange_explicit(p, 0, memory_order_seq_cst) != 0;
}

static PyObject *py_ring_try_push(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long ctl_addr, ring_addr, cap, tail, seen_head, pub_tail;
    unsigned int tag, flags;
    Py_buffer data_buf;
    int do_flush;

    if (!PyArg_ParseTuple(
            args, "KKKKKKIIy*p",
            &ctl_addr, &ring_addr, &cap, &tail, &seen_head, &pub_tail,
            &tag, &flags, &data_buf, &do_flush)) {
        return NULL;
    }

    if (tag == TAG_PADDING || (uint64_t)data_buf.len > cap - REC_HDR_SIZE) {
        PyBuffer_Release(&data_buf);
        PyErr_SetString(PyExc_ValueError, "invalid ring record tag or payload size");
        return NULL;
    }

    uint8_t *ctl = (uint8_t *)(uintptr_t)ctl_addr;
    uint8_t *ring = (uint8_t *)(uintptr_t)ring_addr;
    _Atomic uint64_t *head_p = (_Atomic uint64_t *)(ctl + CTL_HEAD);
    _Atomic uint64_t *tail_p = (_Atomic uint64_t *)(ctl + CTL_TAIL);
    _Atomic uint64_t *dwait_p = (_Atomic uint64_t *)(ctl + CTL_DATA_WAIT);
    _Atomic uint64_t *swait_p = (_Atomic uint64_t *)(ctl + CTL_SPACE_WAIT);

    uint64_t dlen = (uint64_t)data_buf.len;
    uint64_t size = align_up_8(REC_HDR_SIZE + dlen);
    uint64_t pos = tail % cap;
    uint64_t remaining = cap - pos;
    uint64_t padding = (size > remaining) ? remaining : 0ULL;
    uint64_t needed = padding + size;

    uint64_t cur_room = cap - (tail - seen_head);
    int has_room = (cur_room >= needed);
    if (!has_room) {
        uint64_t h = atomic_load_explicit(head_p, memory_order_seq_cst);
        if (h < seen_head || h > pub_tail || (h & 7ULL) != 0 || (tail - h) > cap) {
            PyBuffer_Release(&data_buf);
            PyErr_SetString(PyExc_ValueError, "corrupted peer ring head");
            return NULL;
        }
        seen_head = h;
        cur_room = cap - (tail - seen_head);
        has_room = (cur_room >= needed);
        if (!has_room) {
            atomic_store_explicit(swait_p, 1, memory_order_seq_cst);
            h = atomic_load_explicit(head_p, memory_order_seq_cst);
            if (h < seen_head || h > pub_tail || (h & 7ULL) != 0 || (tail - h) > cap) {
                PyBuffer_Release(&data_buf);
                PyErr_SetString(PyExc_ValueError, "corrupted peer ring head");
                return NULL;
            }
            seen_head = h;
            cur_room = cap - (tail - seen_head);
            has_room = (cur_room >= needed);
        }
    }

    int ok = 0;
    if (!has_room) {
        if (padding != 0 && cur_room >= padding) {
            wr_u64(ring + pos, pack_rec_hdr((uint32_t)padding, TAG_PADDING, 0));
            tail += padding;
        }
    } else {
        if (padding != 0) {
            wr_u64(ring + pos, pack_rec_hdr((uint32_t)padding, TAG_PADDING, 0));
            pos = 0;
        }
        wr_u64(ring + pos, pack_rec_hdr((uint32_t)size, (uint16_t)tag, (uint16_t)flags));
        if (dlen > 0) {
            memcpy(ring + pos + REC_HDR_SIZE, data_buf.buf, (size_t)dlen);
        }
        uint64_t pad_tail = size - REC_HDR_SIZE - dlen;
        if (pad_tail > 0) {
            memset(ring + pos + REC_HDR_SIZE + dlen, 0, (size_t)pad_tail);
        }
        tail += needed;
        ok = 1;
    }

    PyBuffer_Release(&data_buf);

    int notify_data = 0;
    if (do_flush && tail != pub_tail) {
        pub_tail = tail;
        atomic_store_explicit(tail_p, tail, memory_order_seq_cst);
        notify_data = clear_if_nonzero_u64(dwait_p);
    }

    return Py_BuildValue("(OKKKO)",
        ok ? Py_True : Py_False,
        (unsigned long long)tail,
        (unsigned long long)seen_head,
        (unsigned long long)pub_tail,
        notify_data ? Py_True : Py_False);
}

static PyObject *py_ring_flush(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long ctl_addr, tail, pub_tail;
    if (!PyArg_ParseTuple(args, "KKK", &ctl_addr, &tail, &pub_tail)) {
        return NULL;
    }
    if (tail == pub_tail) {
        return Py_BuildValue("(KO)", (unsigned long long)pub_tail, Py_False);
    }
    uint8_t *ctl = (uint8_t *)(uintptr_t)ctl_addr;
    _Atomic uint64_t *tail_p = (_Atomic uint64_t *)(ctl + CTL_TAIL);
    _Atomic uint64_t *dwait_p = (_Atomic uint64_t *)(ctl + CTL_DATA_WAIT);
    atomic_store_explicit(tail_p, tail, memory_order_seq_cst);
    int notify = clear_if_nonzero_u64(dwait_p);
    return Py_BuildValue("(KO)", (unsigned long long)tail, notify ? Py_True : Py_False);
}

static PyObject *py_ring_try_pop(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long ctl_addr, ring_addr, cap, head, seen_tail;
    int arm_wait;
    if (!PyArg_ParseTuple(args, "KKKKKp", &ctl_addr, &ring_addr, &cap, &head, &seen_tail, &arm_wait)) {
        return NULL;
    }

    uint8_t *ctl = (uint8_t *)(uintptr_t)ctl_addr;
    const uint8_t *ring = (const uint8_t *)(uintptr_t)ring_addr;
    _Atomic uint64_t *head_p = (_Atomic uint64_t *)(ctl + CTL_HEAD);
    _Atomic uint64_t *tail_p = (_Atomic uint64_t *)(ctl + CTL_TAIL);
    _Atomic uint64_t *dwait_p = (_Atomic uint64_t *)(ctl + CTL_DATA_WAIT);
    _Atomic uint64_t *swait_p = (_Atomic uint64_t *)(ctl + CTL_SPACE_WAIT);

    int notify_space = 0;

    for (;;) {
        uint64_t avail = seen_tail - head;
        if (avail < REC_HDR_SIZE) {
            uint64_t t = atomic_load_explicit(tail_p, memory_order_seq_cst);
            if (t < seen_tail || t < head || (t & 7ULL) != 0 || (t - head) > cap) {
                PyErr_SetString(PyExc_ValueError, "corrupted peer ring tail");
                return NULL;
            }
            seen_tail = t;
            avail = seen_tail - head;
            if (avail < REC_HDR_SIZE) {
                if (arm_wait) {
                    atomic_store_explicit(dwait_p, 1, memory_order_seq_cst);
                    t = atomic_load_explicit(tail_p, memory_order_seq_cst);
                    if (t < seen_tail || t < head || (t & 7ULL) != 0 || (t - head) > cap) {
                        PyErr_SetString(PyExc_ValueError, "corrupted peer ring tail");
                        return NULL;
                    }
                    seen_tail = t;
                    avail = seen_tail - head;
                }
                if (avail < REC_HDR_SIZE) {
                    return Py_BuildValue("(OKKOIIO)",
                        Py_False,
                        (unsigned long long)head,
                        (unsigned long long)seen_tail,
                        notify_space ? Py_True : Py_False,
                        0U, 0U, Py_None);
                }
            }
        }

        uint64_t pos = head % cap;
        uint64_t hdr = rd_u64(ring + pos);
        uint32_t total = (uint32_t)(hdr & 0xFFFFFFFFULL);
        uint16_t tag = (uint16_t)((hdr >> 32) & 0xFFFFU);
        uint16_t flags = (uint16_t)((hdr >> 48) & 0xFFFFU);
        uint64_t remaining = cap - pos;

        if (total < REC_HDR_SIZE || (total & 7U) != 0 || total > remaining || total > avail) {
            PyErr_SetString(PyExc_ValueError, "corrupted ring record header");
            return NULL;
        }

        if (tag == TAG_PADDING) {
            head += total;
            atomic_store_explicit(head_p, head, memory_order_seq_cst);
            if (clear_if_nonzero_u64(swait_p)) {
                notify_space = 1;
            }
            continue;
        }

        Py_ssize_t payload_len = (Py_ssize_t)(total - REC_HDR_SIZE);
        PyObject *payload = PyBytes_FromStringAndSize((const char *)(ring + pos + REC_HDR_SIZE), payload_len);
        if (!payload) {
            return NULL;
        }
        head += total;
        atomic_store_explicit(head_p, head, memory_order_seq_cst);
        if (clear_if_nonzero_u64(swait_p)) {
            notify_space = 1;
        }

        return Py_BuildValue("(OKKOIIN)",
            Py_True,
            (unsigned long long)head,
            (unsigned long long)seen_tail,
            notify_space ? Py_True : Py_False,
            (unsigned int)tag,
            (unsigned int)flags,
            payload);
    }
}

static PyObject *py_ring_has_data(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long ctl_addr, head, seen_tail;
    if (!PyArg_ParseTuple(args, "KKK", &ctl_addr, &head, &seen_tail)) {
        return NULL;
    }
    if (seen_tail - head >= REC_HDR_SIZE) {
        return Py_NewRef(Py_True);
    }
    uint8_t *ctl = (uint8_t *)(uintptr_t)ctl_addr;
    const _Atomic uint64_t *tail_p = (const _Atomic uint64_t *)(ctl + CTL_TAIL);
    uint64_t t = atomic_load_explicit(tail_p, memory_order_acquire);
    return Py_NewRef((t - head >= REC_HDR_SIZE) ? Py_True : Py_False);
}

static PyObject *py_ring_try_pop_spin(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long ctl_addr, ring_addr, cap, head, seen_tail, spin_us;
    int arm_wait;
    if (!PyArg_ParseTuple(args, "KKKKKKp", &ctl_addr, &ring_addr, &cap, &head, &seen_tail, &spin_us, &arm_wait)) {
        return NULL;
    }

    uint8_t *ctl = (uint8_t *)(uintptr_t)ctl_addr;
    const uint8_t *ring = (const uint8_t *)(uintptr_t)ring_addr;
    _Atomic uint64_t *head_p = (_Atomic uint64_t *)(ctl + CTL_HEAD);
    _Atomic uint64_t *tail_p = (_Atomic uint64_t *)(ctl + CTL_TAIL);
    _Atomic uint64_t *dwait_p = (_Atomic uint64_t *)(ctl + CTL_DATA_WAIT);
    _Atomic uint64_t *swait_p = (_Atomic uint64_t *)(ctl + CTL_SPACE_WAIT);

    int notify_space = 0;

    for (;;) {
        uint64_t avail = seen_tail - head;
        if (avail < REC_HDR_SIZE) {
            uint64_t t = atomic_load_explicit(tail_p, memory_order_acquire);
            if (t < seen_tail || t < head || (t & 7ULL) != 0 || (t - head) > cap) {
                PyErr_SetString(PyExc_ValueError, "corrupted peer ring tail");
                return NULL;
            }
            seen_tail = t;
            avail = seen_tail - head;
            if (avail < REC_HDR_SIZE && spin_us > 0) {
                Py_BEGIN_ALLOW_THREADS
                uint64_t deadline = monotonic_ns() + spin_us * 1000ULL;
                for (;;) {
                    for (int i = 0; i < 16; ++i) {
                        cpu_pause();
                        t = atomic_load_explicit(tail_p, memory_order_acquire);
                        if (t != head) {
                            goto spin_done;
                        }
                    }
                    if (monotonic_ns() >= deadline) {
                        t = atomic_load_explicit(tail_p, memory_order_acquire);
                        break;
                    }
                }
spin_done:
                Py_END_ALLOW_THREADS
                if (t < seen_tail || t < head || (t & 7ULL) != 0 || (t - head) > cap) {
                    PyErr_SetString(PyExc_ValueError, "corrupted peer ring tail");
                    return NULL;
                }
                seen_tail = t;
                avail = seen_tail - head;
                spin_us = 0;
            }
            if (avail < REC_HDR_SIZE) {
                if (arm_wait) {
                    atomic_store_explicit(dwait_p, 1, memory_order_seq_cst);
                    t = atomic_load_explicit(tail_p, memory_order_seq_cst);
                    if (t < seen_tail || t < head || (t & 7ULL) != 0 || (t - head) > cap) {
                        PyErr_SetString(PyExc_ValueError, "corrupted peer ring tail");
                        return NULL;
                    }
                    seen_tail = t;
                    avail = seen_tail - head;
                }
                if (avail < REC_HDR_SIZE) {
                    return Py_BuildValue("(OKKOIIO)",
                        Py_False,
                        (unsigned long long)head,
                        (unsigned long long)seen_tail,
                        notify_space ? Py_True : Py_False,
                        0U, 0U, Py_None);
                }
            }
        }

        uint64_t pos = head % cap;
        uint64_t hdr = rd_u64(ring + pos);
        uint32_t total = (uint32_t)(hdr & 0xFFFFFFFFULL);
        uint16_t tag = (uint16_t)((hdr >> 32) & 0xFFFFU);
        uint16_t flags = (uint16_t)((hdr >> 48) & 0xFFFFU);
        uint64_t remaining = cap - pos;

        if (total < REC_HDR_SIZE || (total & 7U) != 0 || total > remaining || total > avail) {
            PyErr_SetString(PyExc_ValueError, "corrupted ring record header");
            return NULL;
        }

        if (tag == TAG_PADDING) {
            head += total;
            atomic_store_explicit(head_p, head, memory_order_seq_cst);
            if (clear_if_nonzero_u64(swait_p)) {
                notify_space = 1;
            }
            continue;
        }

        Py_ssize_t payload_len = (Py_ssize_t)(total - REC_HDR_SIZE);
        PyObject *payload = PyBytes_FromStringAndSize((const char *)(ring + pos + REC_HDR_SIZE), payload_len);
        if (!payload) {
            return NULL;
        }
        head += total;
        atomic_store_explicit(head_p, head, memory_order_seq_cst);
        if (clear_if_nonzero_u64(swait_p)) {
            notify_space = 1;
        }

        return Py_BuildValue("(OKKOIIN)",
            Py_True,
            (unsigned long long)head,
            (unsigned long long)seen_tail,
            notify_space ? Py_True : Py_False,
            (unsigned int)tag,
            (unsigned int)flags,
            payload);
    }
}

static PyObject *py_ring_try_pop_many(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long ctl_addr, ring_addr, cap, head, seen_tail;
    unsigned int max_items;
    if (!PyArg_ParseTuple(args, "KKKKKI", &ctl_addr, &ring_addr, &cap, &head, &seen_tail, &max_items)) {
        return NULL;
    }

    uint8_t *ctl = (uint8_t *)(uintptr_t)ctl_addr;
    const uint8_t *ring = (const uint8_t *)(uintptr_t)ring_addr;
    _Atomic uint64_t *head_p = (_Atomic uint64_t *)(ctl + CTL_HEAD);
    _Atomic uint64_t *tail_p = (_Atomic uint64_t *)(ctl + CTL_TAIL);
    _Atomic uint64_t *swait_p = (_Atomic uint64_t *)(ctl + CTL_SPACE_WAIT);

    PyObject *items = PyList_New(0);
    if (!items) return NULL;

    uint64_t orig_head = head;
    int notify_space = 0;

    while ((unsigned int)PyList_GET_SIZE(items) < max_items) {
        uint64_t avail = seen_tail - head;
        if (avail < REC_HDR_SIZE) {
            uint64_t t = atomic_load_explicit(tail_p, memory_order_acquire);
            if (t < seen_tail || t < head || (t & 7ULL) != 0 || (t - head) > cap) {
                if (head != orig_head) {
                    atomic_store_explicit(head_p, head, memory_order_seq_cst);
                }
                Py_DECREF(items);
                PyErr_SetString(PyExc_ValueError, "corrupted peer ring tail");
                return NULL;
            }
            seen_tail = t;
            avail = seen_tail - head;
            if (avail < REC_HDR_SIZE) {
                break;
            }
        }

        uint64_t pos = head % cap;
        uint64_t hdr = rd_u64(ring + pos);
        uint32_t total = (uint32_t)(hdr & 0xFFFFFFFFULL);
        uint16_t tag = (uint16_t)((hdr >> 32) & 0xFFFFU);
        uint16_t flags = (uint16_t)((hdr >> 48) & 0xFFFFU);
        uint64_t remaining = cap - pos;

        if (total < REC_HDR_SIZE || (total & 7U) != 0 || total > remaining || total > avail) {
            if (head != orig_head) {
                atomic_store_explicit(head_p, head, memory_order_seq_cst);
            }
            Py_DECREF(items);
            PyErr_SetString(PyExc_ValueError, "corrupted ring record header");
            return NULL;
        }

        if (tag == TAG_PADDING) {
            head += total;
            continue;
        }

        Py_ssize_t payload_len = (Py_ssize_t)(total - REC_HDR_SIZE);
        PyObject *payload = PyBytes_FromStringAndSize((const char *)(ring + pos + REC_HDR_SIZE), payload_len);
        if (!payload) {
            if (head != orig_head) {
                atomic_store_explicit(head_p, head, memory_order_seq_cst);
            }
            Py_DECREF(items);
            return NULL;
        }
        PyObject *tup = Py_BuildValue("(IIN)", (unsigned int)tag, (unsigned int)flags, payload);
        if (!tup) {
            if (head != orig_head) {
                atomic_store_explicit(head_p, head, memory_order_seq_cst);
            }
            Py_DECREF(items);
            return NULL;
        }
        if (PyList_Append(items, tup) < 0) {
            Py_DECREF(tup);
            if (head != orig_head) {
                atomic_store_explicit(head_p, head, memory_order_seq_cst);
            }
            Py_DECREF(items);
            return NULL;
        }
        Py_DECREF(tup);
        head += total;
    }

    if (head != orig_head) {
        atomic_store_explicit(head_p, head, memory_order_seq_cst);
        if (clear_if_nonzero_u64(swait_p)) {
            notify_space = 1;
        }
    }

    return Py_BuildValue("(NKKO)",
        items,
        (unsigned long long)head,
        (unsigned long long)seen_tail,
        notify_space ? Py_True : Py_False);
}

static PyObject *py_ring_arm_data_wait(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long ctl_addr, head;
    if (!PyArg_ParseTuple(args, "KK", &ctl_addr, &head)) {
        return NULL;
    }
    uint8_t *ctl = (uint8_t *)(uintptr_t)ctl_addr;
    _Atomic uint64_t *tail_p = (_Atomic uint64_t *)(ctl + CTL_TAIL);
    _Atomic uint64_t *dwait_p = (_Atomic uint64_t *)(ctl + CTL_DATA_WAIT);
    atomic_store_explicit(dwait_p, 1, memory_order_seq_cst);
    uint64_t t = atomic_load_explicit(tail_p, memory_order_seq_cst);
    return Py_NewRef((t != head) ? Py_True : Py_False);
}

static PyObject *py_spin_wait_ne_u64(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long addr, expected_eq, timeout_us;
    if (!PyArg_ParseTuple(args, "KKK", &addr, &expected_eq, &timeout_us)) {
        return NULL;
    }
    const _Atomic uint64_t *p = (const _Atomic uint64_t *)(uintptr_t)addr;
    uint64_t v = atomic_load_explicit(p, memory_order_acquire);
    if (v == expected_eq && timeout_us > 0) {
        Py_BEGIN_ALLOW_THREADS
        uint64_t deadline = monotonic_ns() + timeout_us * 1000ULL;
        for (;;) {
            for (int i = 0; i < 16; ++i) {
                cpu_pause();
                v = atomic_load_explicit(p, memory_order_acquire);
                if (v != expected_eq) {
                    goto done;
                }
            }
            if (monotonic_ns() >= deadline) {
                v = atomic_load_explicit(p, memory_order_acquire);
                break;
            }
        }
done:
        Py_END_ALLOW_THREADS
    }
    return PyLong_FromUnsignedLongLong((unsigned long long)v);
}

/* =========================================================================
 * Part 2: SWMR SHM TP Broadcast primitives
 * ========================================================================= */

typedef struct {
    uint64_t magic;
    uint32_t tp_size;
    uint32_t req_cap;
    uint32_t rep_cap;
    uint32_t fault_cap;
    uint64_t req_data_off;
    uint64_t rep0_data_off;
    uint64_t fault_data_off;
    uint64_t req_slot_stride;
    uint64_t rep_slot_stride;
} TpShmHeader;

typedef struct {
    _Atomic uint64_t req_seq;
    uint64_t         target_mask;
    uint32_t         req_len;
    uint32_t         req_kind;
    _Atomic uint32_t req_futex;
    _Atomic uint32_t workers_sleeping;
    uint64_t         slot1_target_mask;
    uint32_t         slot1_req_len;
    uint32_t         slot1_req_kind;
    uint32_t         _pad[2];
} TpShmReqCtl;

typedef struct {
    _Atomic uint64_t done_seq;
    uint32_t         status;
    uint32_t         reply_len;
    _Atomic uint32_t done_futex;
    _Atomic uint32_t coord_waiting;
    uint32_t         slot1_status;
    uint32_t         slot1_reply_len;
} TpShmRankCtl;

#define TP_STATUS_OK    0U
#define TP_STATUS_FULL  1U
#define TP_STATUS_FAULT 2U
#define TP_STATUS_ERR   3U

static PyObject *py_tp_shm_publish_req(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long base_addr, seq, target_mask;
    unsigned int req_kind;
    Py_buffer payload;
    if (!PyArg_ParseTuple(args, "KKIKy*", &base_addr, &seq, &req_kind, &target_mask, &payload)) {
        return NULL;
    }
    uint8_t *base = (uint8_t *)(uintptr_t)base_addr;
    const TpShmHeader *hdr = (const TpShmHeader *)base;
    if ((uint64_t)payload.len > (uint64_t)hdr->req_cap) {
        PyBuffer_Release(&payload);
        PyErr_SetString(PyExc_ValueError, "payload exceeds SWMR TP SHM req_cap");
        return NULL;
    }
    const int dual = (hdr->req_slot_stride > 0ULL);
    const uint32_t slot = dual ? (uint32_t)(seq & 1ULL) : 0U;
    if (payload.len > 0) {
        uint8_t *dst = base + hdr->req_data_off + (uint64_t)slot * hdr->req_slot_stride;
        const void *src = payload.buf;
        size_t n = (size_t)payload.len;
        if (n >= 16384U) {
            Py_BEGIN_ALLOW_THREADS
            memcpy(dst, src, n);
            Py_END_ALLOW_THREADS
        } else {
            memcpy(dst, src, n);
        }
    }
    TpShmReqCtl *rctl = (TpShmReqCtl *)(base + 64);
    if (slot == 0U) {
        rctl->target_mask = target_mask;
        rctl->req_len = (uint32_t)payload.len;
        rctl->req_kind = req_kind;
    } else {
        rctl->slot1_target_mask = target_mask;
        rctl->slot1_req_len = (uint32_t)payload.len;
        rctl->slot1_req_kind = req_kind;
    }
    PyBuffer_Release(&payload);

    atomic_store_explicit(&rctl->req_seq, seq, memory_order_release);
    atomic_store_explicit(&rctl->req_futex, (uint32_t)seq, memory_order_seq_cst);
    if (atomic_load_explicit(&rctl->workers_sleeping, memory_order_seq_cst) != 0) {
        futex_wake_u32_impl((void *)&rctl->req_futex, INT_MAX);
    }
    Py_RETURN_NONE;
}

static PyObject *py_tp_shm_wait_req(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long base_addr, last_seq, spin_us, futex_timeout_us;
    if (!PyArg_ParseTuple(args, "KKKK", &base_addr, &last_seq, &spin_us, &futex_timeout_us)) {
        return NULL;
    }
    uint8_t *base = (uint8_t *)(uintptr_t)base_addr;
    const TpShmHeader *hdr = (const TpShmHeader *)base;
    TpShmReqCtl *rctl = (TpShmReqCtl *)(base + 64);
    uint64_t target = last_seq + 1ULL;
    uint64_t seq = atomic_load_explicit(&rctl->req_seq, memory_order_acquire);

    if (seq < target) {
        Py_BEGIN_ALLOW_THREADS
        if (spin_us > 0) {
            uint64_t deadline = monotonic_ns() + spin_us * 1000ULL;
            for (;;) {
                for (int i = 0; i < 16; ++i) {
                    cpu_pause();
                    seq = atomic_load_explicit(&rctl->req_seq, memory_order_acquire);
                    if (seq >= target) {
                        goto got_req;
                    }
                }
                if (monotonic_ns() >= deadline) {
                    seq = atomic_load_explicit(&rctl->req_seq, memory_order_acquire);
                    break;
                }
            }
        }
        if (seq < target) {
            uint64_t wait_deadline = (futex_timeout_us > 0)
                ? (monotonic_ns() + futex_timeout_us * 1000ULL)
                : 0ULL;
            atomic_fetch_add_explicit(&rctl->workers_sleeping, 1U, memory_order_seq_cst);
            for (;;) {
                uint32_t cur_fx = atomic_load_explicit(&rctl->req_futex, memory_order_seq_cst);
                seq = atomic_load_explicit(&rctl->req_seq, memory_order_seq_cst);
                if (seq >= target) {
                    break;
                }
                uint64_t rem_us = 0ULL;
                if (futex_timeout_us > 0) {
                    uint64_t now = monotonic_ns();
                    if (now >= wait_deadline) {
                        break;
                    }
                    rem_us = (wait_deadline - now + 999ULL) / 1000ULL;
                    if (rem_us == 0ULL) {
                        rem_us = 1ULL;
                    }
                }
                int rc = futex_wait_u32_impl((void *)&rctl->req_futex, cur_fx, rem_us);
                seq = atomic_load_explicit(&rctl->req_seq, memory_order_acquire);
                if (seq >= target || rc == -ETIMEDOUT) {
                    break;
                }
            }
            atomic_fetch_sub_explicit(&rctl->workers_sleeping, 1U, memory_order_seq_cst);
        }
got_req:
        Py_END_ALLOW_THREADS
    }

    if (seq < target) {
        Py_RETURN_NONE;
    }
    const int dual = (hdr->req_slot_stride > 0ULL);
    const uint64_t delivered = dual ? target : seq;
    const uint32_t slot = dual ? (uint32_t)(delivered & 1ULL) : 0U;
    uint32_t kind = (slot == 0U) ? rctl->req_kind : rctl->slot1_req_kind;
    uint64_t mask = (slot == 0U) ? rctl->target_mask : rctl->slot1_target_mask;
    uint32_t rlen = (slot == 0U) ? rctl->req_len : rctl->slot1_req_len;
    return Py_BuildValue("(KIKI)",
        (unsigned long long)delivered,
        (unsigned int)kind,
        (unsigned long long)mask,
        (unsigned int)rlen);
}

static PyObject *py_tp_shm_publish_done(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long base_addr, seq;
    unsigned int rank, status;
    Py_buffer payload;
    if (!PyArg_ParseTuple(args, "KIKIy*", &base_addr, &rank, &seq, &status, &payload)) {
        return NULL;
    }
    uint8_t *base = (uint8_t *)(uintptr_t)base_addr;
    const TpShmHeader *hdr = (const TpShmHeader *)base;
    if (rank >= hdr->tp_size) {
        PyBuffer_Release(&payload);
        PyErr_SetString(PyExc_ValueError, "invalid TP rank");
        return NULL;
    }

    const int dual = (hdr->req_slot_stride > 0ULL);
    const uint32_t slot = dual ? (uint32_t)(seq & 1ULL) : 0U;
    uint32_t rlen = (uint32_t)payload.len;
    if (rlen > 0) {
        if (rank == 0 && status == TP_STATUS_FULL) {
            if ((uint64_t)payload.len > (uint64_t)hdr->rep_cap) {
                PyBuffer_Release(&payload);
                PyErr_SetString(PyExc_ValueError, "reply exceeds SWMR TP SHM rep_cap");
                return NULL;
            }
            memcpy(base + hdr->rep0_data_off + (uint64_t)slot * hdr->rep_slot_stride,
                   payload.buf, (size_t)payload.len);
        } else {
            if ((uint64_t)payload.len > (uint64_t)hdr->fault_cap) {
                PyBuffer_Release(&payload);
                PyErr_SetString(PyExc_ValueError, "fault/error exceeds SWMR TP SHM fault_cap");
                return NULL;
            }
            uint64_t fault_idx = dual ? ((uint64_t)rank * 2ULL + (uint64_t)slot) : (uint64_t)rank;
            memcpy(base + hdr->fault_data_off + fault_idx * hdr->fault_cap,
                   payload.buf, (size_t)payload.len);
        }
    }
    PyBuffer_Release(&payload);

    TpShmRankCtl *rk = (TpShmRankCtl *)(base + 128 + 64ULL * rank);
    if (slot == 0U) {
        rk->status = status;
        rk->reply_len = rlen;
    } else {
        rk->slot1_status = status;
        rk->slot1_reply_len = rlen;
    }
    atomic_store_explicit(&rk->done_seq, seq, memory_order_release);
    atomic_store_explicit(&rk->done_futex, (uint32_t)seq, memory_order_seq_cst);
    if (atomic_load_explicit(&rk->coord_waiting, memory_order_seq_cst) != 0) {
        futex_wake_u32_impl((void *)&rk->done_futex, 1);
    }
    Py_RETURN_NONE;
}

static PyObject *py_tp_shm_wait_all_done(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long base_addr, seq, spin_us, futex_timeout_us;
    unsigned int tp_size;
    int expect_full_r0;
    unsigned int start_rank = 0;
    if (!PyArg_ParseTuple(args, "KIKKKp|I", &base_addr, &tp_size, &seq, &spin_us, &futex_timeout_us, &expect_full_r0, &start_rank)) {
        return NULL;
    }
    if (start_rank > 0U) {
        expect_full_r0 = 0;
    }
    if (start_rank >= tp_size) {
        PyObject *empty = PyBytes_FromStringAndSize("", 0);
        if (!empty) return NULL;
        return Py_BuildValue("(iN)", 0, empty);
    }
    uint8_t *base = (uint8_t *)(uintptr_t)base_addr;
    const TpShmHeader *hdr = (const TpShmHeader *)base;
    if (tp_size > hdr->tp_size) {
        PyErr_SetString(PyExc_ValueError, "tp_size exceeds SWMR TP SHM header");
        return NULL;
    }
    const int dual = (hdr->req_slot_stride > 0ULL);
    const uint32_t slot = dual ? (uint32_t)(seq & 1ULL) : 0U;

    uint32_t r_cur = start_rank;
    while (r_cur < tp_size) {
        TpShmRankCtl *rk = (TpShmRankCtl *)(base + 128 + 64ULL * r_cur);
        if (atomic_load_explicit(&rk->done_seq, memory_order_acquire) < seq) {
            break;
        }
        ++r_cur;
    }
    int all_done = (r_cur >= tp_size);

    if (!all_done) {
        Py_BEGIN_ALLOW_THREADS
        if (spin_us > 0) {
            uint64_t deadline = monotonic_ns() + spin_us * 1000ULL;
            for (;;) {
                for (int i = 0; i < 16; ++i) {
                    TpShmRankCtl *rk = (TpShmRankCtl *)(base + 128 + 64ULL * r_cur);
                    while (atomic_load_explicit(&rk->done_seq, memory_order_acquire) >= seq) {
                        ++r_cur;
                        if (r_cur >= tp_size) {
                            all_done = 1;
                            goto done_wait;
                        }
                        rk = (TpShmRankCtl *)(base + 128 + 64ULL * r_cur);
                    }
                    cpu_pause();
                }
                if (monotonic_ns() >= deadline) {
                    break;
                }
            }
        }
        if (!all_done) {
            uint64_t wait_deadline = (futex_timeout_us > 0)
                ? (monotonic_ns() + futex_timeout_us * 1000ULL)
                : 0ULL;
            all_done = 1;
            for (uint32_t r = r_cur; r < tp_size; ++r) {
                TpShmRankCtl *rk = (TpShmRankCtl *)(base + 128 + 64ULL * r);
                if (atomic_load_explicit(&rk->done_seq, memory_order_acquire) >= seq) {
                    continue;
                }
                atomic_store_explicit(&rk->coord_waiting, 1U, memory_order_seq_cst);
                for (;;) {
                    uint32_t cur_fx = atomic_load_explicit(&rk->done_futex, memory_order_seq_cst);
                    if (atomic_load_explicit(&rk->done_seq, memory_order_seq_cst) >= seq) {
                        break;
                    }
                    uint64_t rem_us = 0ULL;
                    if (futex_timeout_us > 0) {
                        uint64_t now = monotonic_ns();
                        if (now >= wait_deadline) {
                            break;
                        }
                        rem_us = (wait_deadline - now + 999ULL) / 1000ULL;
                        if (rem_us == 0ULL) {
                            rem_us = 1ULL;
                        }
                    }
                    int rc = futex_wait_u32_impl((void *)&rk->done_futex, cur_fx, rem_us);
                    if (atomic_load_explicit(&rk->done_seq, memory_order_acquire) >= seq
                        || rc == -ETIMEDOUT) {
                        break;
                    }
                }
                atomic_store_explicit(&rk->coord_waiting, 0U, memory_order_seq_cst);
                if (atomic_load_explicit(&rk->done_seq, memory_order_acquire) < seq) {
                    all_done = 0;
                    break;
                }
            }
        }
done_wait:
        Py_END_ALLOW_THREADS
    }

    if (!all_done) {
        Py_RETURN_NONE;
    }

    int fast_ok = 1;
    TpShmRankCtl *rk0 = (TpShmRankCtl *)(base + 128);
    uint32_t r0_status = (slot == 0U) ? rk0->status : rk0->slot1_status;
    uint32_t r0_rlen = (slot == 0U) ? rk0->reply_len : rk0->slot1_reply_len;
    if (start_rank == 0U) {
        fast_ok = (expect_full_r0 ? (r0_status == TP_STATUS_FULL) : (r0_status == TP_STATUS_OK));
    }
    if (fast_ok) {
        uint32_t r_begin = (start_rank > 1U) ? start_rank : 1U;
        for (uint32_t r = r_begin; r < tp_size; ++r) {
            TpShmRankCtl *rk = (TpShmRankCtl *)(base + 128 + 64ULL * r);
            uint32_t st = (slot == 0U) ? rk->status : rk->slot1_status;
            if (st != TP_STATUS_OK) {
                fast_ok = 0;
                break;
            }
        }
    }

    if (fast_ok) {
        PyObject *b0;
        if (expect_full_r0) {
            if (r0_rlen > hdr->rep_cap) {
                PyErr_SetString(PyExc_ValueError, "SWMR reply exceeds rep_cap");
                return NULL;
            }
            b0 = PyBytes_FromStringAndSize(
                (const char *)(base + hdr->rep0_data_off + (uint64_t)slot * hdr->rep_slot_stride),
                (Py_ssize_t)r0_rlen);
        } else {
            b0 = PyBytes_FromStringAndSize("", 0);
        }
        if (!b0) return NULL;
        return Py_BuildValue("(iN)", 0, b0);
    }

    PyObject *list = PyList_New((Py_ssize_t)tp_size);
    if (!list) return NULL;
    for (uint32_t r = 0; r < tp_size; ++r) {
        if (r < start_rank) {
            PyObject *b = PyBytes_FromStringAndSize("", 0);
            if (!b) { Py_DECREF(list); return NULL; }
            PyObject *tup = Py_BuildValue("(IN)", (unsigned int)TP_STATUS_OK, b);
            if (!tup) { Py_DECREF(list); return NULL; }
            PyList_SET_ITEM(list, (Py_ssize_t)r, tup);
            continue;
        }
        TpShmRankCtl *rk = (TpShmRankCtl *)(base + 128 + 64ULL * r);
        uint32_t st = (slot == 0U) ? rk->status : rk->slot1_status;
        uint32_t rlen = (slot == 0U) ? rk->reply_len : rk->slot1_reply_len;
        const char *src = "";
        Py_ssize_t slen = 0;
        if (r == 0 && st == TP_STATUS_FULL) {
            if (rlen > hdr->rep_cap) {
                Py_DECREF(list);
                PyErr_SetString(PyExc_ValueError, "SWMR reply exceeds rep_cap");
                return NULL;
            }
            src = (const char *)(base + hdr->rep0_data_off + (uint64_t)slot * hdr->rep_slot_stride);
            slen = (Py_ssize_t)rlen;
        } else if (rlen > 0 && (st == TP_STATUS_FAULT || st == TP_STATUS_ERR)) {
            if (rlen > hdr->fault_cap) {
                Py_DECREF(list);
                PyErr_SetString(PyExc_ValueError, "SWMR fault payload exceeds fault_cap");
                return NULL;
            }
            uint64_t fault_idx = dual ? ((uint64_t)r * 2ULL + (uint64_t)slot) : (uint64_t)r;
            src = (const char *)(base + hdr->fault_data_off + fault_idx * hdr->fault_cap);
            slen = (Py_ssize_t)rlen;
        }
        PyObject *b = PyBytes_FromStringAndSize(src, slen);
        if (!b) { Py_DECREF(list); return NULL; }
        PyObject *tup = Py_BuildValue("(IN)", (unsigned int)st, b);
        if (!tup) { Py_DECREF(list); return NULL; }
        PyList_SET_ITEM(list, (Py_ssize_t)r, tup);
    }
    return Py_BuildValue("(iN)", 1, list);
}

static PyObject *py_tp_shm_try_wait_all_done(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long base_addr, seq;
    unsigned int tp_size;
    int expect_full_r0;
    unsigned int start_rank = 0;
    if (!PyArg_ParseTuple(args, "KIKp|I", &base_addr, &tp_size, &seq, &expect_full_r0, &start_rank)) {
        return NULL;
    }
    if (start_rank > 0U) {
        expect_full_r0 = 0;
    }
    if (start_rank >= tp_size) {
        PyObject *empty = PyBytes_FromStringAndSize("", 0);
        if (!empty) return NULL;
        return Py_BuildValue("(iN)", 0, empty);
    }
    uint8_t *base = (uint8_t *)(uintptr_t)base_addr;
    const TpShmHeader *hdr = (const TpShmHeader *)base;
    if (tp_size > hdr->tp_size) {
        PyErr_SetString(PyExc_ValueError, "tp_size exceeds SWMR TP SHM header");
        return NULL;
    }
    const int dual = (hdr->req_slot_stride > 0ULL);
    const uint32_t slot = dual ? (uint32_t)(seq & 1ULL) : 0U;

    int all_done = 1;
    int any_err = 0;
    for (uint32_t r = start_rank; r < tp_size; ++r) {
        TpShmRankCtl *rk = (TpShmRankCtl *)(base + 128 + 64ULL * r);
        uint64_t dseq = atomic_load_explicit(&rk->done_seq, memory_order_acquire);
        if (dseq < seq) {
            all_done = 0;
        } else {
            uint32_t st = (slot == 0U) ? rk->status : rk->slot1_status;
            if (st == TP_STATUS_ERR || st == TP_STATUS_FAULT) {
                any_err = 1;
            }
        }
    }
    if (!all_done && !any_err) {
        Py_RETURN_NONE;
    }

    if (all_done && !any_err) {
        int fast_ok = 1;
        TpShmRankCtl *rk0 = (TpShmRankCtl *)(base + 128);
        uint32_t r0_status = (slot == 0U) ? rk0->status : rk0->slot1_status;
        uint32_t r0_rlen = (slot == 0U) ? rk0->reply_len : rk0->slot1_reply_len;
        if (start_rank == 0U) {
            fast_ok = (expect_full_r0 ? (r0_status == TP_STATUS_FULL) : (r0_status == TP_STATUS_OK));
        }
        if (fast_ok) {
            uint32_t r_begin = (start_rank > 1U) ? start_rank : 1U;
            for (uint32_t r = r_begin; r < tp_size; ++r) {
                TpShmRankCtl *rk = (TpShmRankCtl *)(base + 128 + 64ULL * r);
                uint32_t st = (slot == 0U) ? rk->status : rk->slot1_status;
                if (st != TP_STATUS_OK) {
                    fast_ok = 0;
                    break;
                }
            }
        }
        if (fast_ok) {
            PyObject *b0;
            if (expect_full_r0) {
                if (r0_rlen > hdr->rep_cap) {
                    PyErr_SetString(PyExc_ValueError, "SWMR reply exceeds rep_cap");
                    return NULL;
                }
                b0 = PyBytes_FromStringAndSize(
                    (const char *)(base + hdr->rep0_data_off + (uint64_t)slot * hdr->rep_slot_stride),
                    (Py_ssize_t)r0_rlen);
            } else {
                b0 = PyBytes_FromStringAndSize("", 0);
            }
            if (!b0) return NULL;
            return Py_BuildValue("(iN)", 0, b0);
        }
    }

    PyObject *list = PyList_New((Py_ssize_t)tp_size);
    if (!list) return NULL;
    for (uint32_t r = 0; r < tp_size; ++r) {
        if (r < start_rank) {
            PyObject *b = PyBytes_FromStringAndSize("", 0);
            if (!b) { Py_DECREF(list); return NULL; }
            PyObject *tup = Py_BuildValue("(IN)", (unsigned int)TP_STATUS_OK, b);
            if (!tup) { Py_DECREF(list); return NULL; }
            PyList_SET_ITEM(list, (Py_ssize_t)r, tup);
            continue;
        }
        TpShmRankCtl *rk = (TpShmRankCtl *)(base + 128 + 64ULL * r);
        uint64_t dseq = atomic_load_explicit(&rk->done_seq, memory_order_acquire);
        if (dseq < seq) {
            PyObject *b = PyBytes_FromStringAndSize("", 0);
            if (!b) { Py_DECREF(list); return NULL; }
            PyObject *tup = Py_BuildValue("(IN)", (unsigned int)TP_STATUS_OK, b);
            if (!tup) { Py_DECREF(list); return NULL; }
            PyList_SET_ITEM(list, (Py_ssize_t)r, tup);
            continue;
        }
        uint32_t st = (slot == 0U) ? rk->status : rk->slot1_status;
        uint32_t rlen = (slot == 0U) ? rk->reply_len : rk->slot1_reply_len;
        const char *src = "";
        Py_ssize_t slen = 0;
        if (r == 0 && st == TP_STATUS_FULL) {
            if (rlen > hdr->rep_cap) {
                Py_DECREF(list);
                PyErr_SetString(PyExc_ValueError, "SWMR reply exceeds rep_cap");
                return NULL;
            }
            src = (const char *)(base + hdr->rep0_data_off + (uint64_t)slot * hdr->rep_slot_stride);
            slen = (Py_ssize_t)rlen;
        } else if (rlen > 0 && (st == TP_STATUS_FAULT || st == TP_STATUS_ERR)) {
            if (rlen > hdr->fault_cap) {
                Py_DECREF(list);
                PyErr_SetString(PyExc_ValueError, "SWMR fault payload exceeds fault_cap");
                return NULL;
            }
            uint64_t fault_idx = dual ? ((uint64_t)r * 2ULL + (uint64_t)slot) : (uint64_t)r;
            src = (const char *)(base + hdr->fault_data_off + fault_idx * hdr->fault_cap);
            slen = (Py_ssize_t)rlen;
        }
        PyObject *b = PyBytes_FromStringAndSize(src, slen);
        if (!b) { Py_DECREF(list); return NULL; }
        PyObject *tup = Py_BuildValue("(IN)", (unsigned int)st, b);
        if (!tup) { Py_DECREF(list); return NULL; }
        PyList_SET_ITEM(list, (Py_ssize_t)r, tup);
    }
    return Py_BuildValue("(iN)", 1, list);
}

/* =========================================================================
 * Part 3: Engine Contract Binary Codec (C11, byte-for-byte with core_v1.json)
 * ========================================================================= */

#define EXT_HDR_BYTES          8U
#define EXEC_MODE_SPEC_VERIFY  6U
#define EXT_ALIGN              8U
#define EXT_FLAG_REQUIRED      1U

#define SLOT_OP_ACQUIRE        1U
#define SLOT_OP_MAP_PAGES      2U
#define SLOT_OP_RESTORE        3U
#define SLOT_OP_SAVE           4U
#define SLOT_OP_RELEASE        5U

#define STORAGE_FIXED_PAGES    0U
#define STORAGE_BYTE_ARENA     1U

#define INPUT_TOKENS           0U
#define INPUT_CHAINED          1U

#define RESTORE_HAS_PTOK       1U
#define RESTORE_HAS_PSCORE     2U
#define RESTORE_DROP_STALE     4U
#define RESTORE_HANDOFF        8U
#define SAVE_HANDOFF           1U

#define MEMBER_ALLOWED_FLAGS   7U
#define PRESSURE_HAS_BLOCKS    1U
#define PRESSURE_HAS_BYTES     2U
#define UNKNOWN_U64            0xFFFFFFFFFFFFFFFFULL

/* Registered Python classes from codec.py / protocol.py */
static struct {
    int ready;
    PyObject *SlotRef;
    PyObject *AttemptId;
    PyObject *BufferSlice;
    PyObject *ArtifactSpan;
    PyObject *SpanEntry;
    PyObject *SnapshotRef;
    PyObject *SaveTarget;
    PyObject *ScoreEntry;
    PyObject *GenerationSpec;
    PyObject *AcquireOp;
    PyObject *MapPagesOp;
    PyObject *RestoreOp;
    PyObject *SaveOp;
    PyObject *ReleaseOp;
    PyObject *ChainedInput;
    PyObject *StepMember;
    PyObject *StepBatch;
    PyObject *StepSubmit;
    PyObject *OpStatus;
    PyObject *WriteReceipt;
    PyObject *StepMemberResult;
    PyObject *StepDone;
    PyObject *StepShape;
    PyObject *AccessRights;
    PyObject *ExecMode;
    PyObject *ExecutionRole;
    PyObject *StorageMode;
    PyObject *StepAction;
    PyObject *InputSource;
    PyObject *ChainResultKind;
    PyObject *OpStatusKind;
    PyObject *MemberStatus;
    PyObject *FinishReason;
    PyObject *RequestCancel;
    PyObject *Credit;
    PyObject *AuxCancel;
    PyObject *PressureSample;
    PyObject *CancelReason;
    PyObject *ThrottleState;
    PyObject *AuxDone;
    PyObject *AuxItemResult;
    PyObject *AuxItemStatus;
    PyObject *actions[8], *sources[8], *kinds[8];
    PyObject *slot_ref, *finish_reason, *tokens, *scores, *ext, *top_scores;
} G;

static void set_ref(PyObject **dst, PyObject *src) {
    Py_XDECREF(*dst);
    *dst = Py_NewRef(src);
}

static PyObject *py_init_contract_types(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *t[42];
    if (!PyArg_ParseTuple(
            args,
            "OOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOO",
            &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6], &t[7], &t[8], &t[9],
            &t[10], &t[11], &t[12], &t[13], &t[14], &t[15], &t[16], &t[17], &t[18], &t[19],
            &t[20], &t[21], &t[22], &t[23], &t[24], &t[25], &t[26], &t[27], &t[28], &t[29],
            &t[30], &t[31], &t[32], &t[33], &t[34], &t[35], &t[36], &t[37], &t[38], &t[39], &t[40], &t[41])) {
        return NULL;
    }
    set_ref(&G.SlotRef, t[0]);
    set_ref(&G.AttemptId, t[1]);
    set_ref(&G.BufferSlice, t[2]);
    set_ref(&G.ArtifactSpan, t[3]);
    set_ref(&G.SpanEntry, t[4]);
    set_ref(&G.SnapshotRef, t[5]);
    set_ref(&G.SaveTarget, t[6]);
    set_ref(&G.ScoreEntry, t[7]);
    set_ref(&G.GenerationSpec, t[8]);
    set_ref(&G.AcquireOp, t[9]);
    set_ref(&G.MapPagesOp, t[10]);
    set_ref(&G.RestoreOp, t[11]);
    set_ref(&G.SaveOp, t[12]);
    set_ref(&G.ReleaseOp, t[13]);
    set_ref(&G.ChainedInput, t[14]);
    set_ref(&G.StepMember, t[15]);
    set_ref(&G.StepBatch, t[16]);
    set_ref(&G.StepSubmit, t[17]);
    set_ref(&G.OpStatus, t[18]);
    set_ref(&G.WriteReceipt, t[19]);
    set_ref(&G.StepMemberResult, t[20]);
    set_ref(&G.StepDone, t[21]);
    set_ref(&G.StepShape, t[22]);
    set_ref(&G.AccessRights, t[23]);
    set_ref(&G.ExecMode, t[24]);
    set_ref(&G.ExecutionRole, t[25]);
    set_ref(&G.StorageMode, t[26]);
    set_ref(&G.StepAction, t[27]);
    set_ref(&G.InputSource, t[28]);
    set_ref(&G.ChainResultKind, t[29]);
    set_ref(&G.OpStatusKind, t[30]);
    set_ref(&G.MemberStatus, t[31]);
    set_ref(&G.FinishReason, t[32]);
    set_ref(&G.RequestCancel, t[33]);
    set_ref(&G.Credit, t[34]);
    set_ref(&G.AuxCancel, t[35]);
    set_ref(&G.PressureSample, t[36]);
    set_ref(&G.CancelReason, t[37]);
    set_ref(&G.ThrottleState, t[38]);
    set_ref(&G.AuxDone, t[39]);
    set_ref(&G.AuxItemResult, t[40]);
    set_ref(&G.AuxItemStatus, t[41]);
    for (size_t i = 0; i < 8; ++i) {
        Py_CLEAR(G.actions[i]);
        Py_CLEAR(G.sources[i]);
        Py_CLEAR(G.kinds[i]);
    }
    // Reuse interned attribute names for each member in a receipt.
#define INTERN_FIELD(field) do { \
        if (!G.field) G.field = PyUnicode_InternFromString(#field); \
        if (!G.field) return NULL; \
    } while (0)
    INTERN_FIELD(slot_ref);
    INTERN_FIELD(finish_reason);
    INTERN_FIELD(tokens);
    INTERN_FIELD(scores);
    INTERN_FIELD(ext);
    INTERN_FIELD(top_scores);
#undef INTERN_FIELD
    G.ready = 1;
    Py_RETURN_NONE;
}

static int ensure_ready(void) {
    if (!G.ready) {
        PyErr_SetString(PyExc_RuntimeError, "init_contract_types not called");
        return -1;
    }
    return 0;
}

/* Dynamic byte buffer for C encoders */
typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} ByteBuf;

static int bb_init(ByteBuf *b, size_t initial) {
    b->data = (uint8_t *)malloc(initial ? initial : 256);
    if (!b->data) {
        PyErr_NoMemory();
        return -1;
    }
    b->len = 0;
    b->cap = initial ? initial : 256;
    return 0;
}

static void bb_free(ByteBuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static int bb_reserve(ByteBuf *b, size_t add) {
    if (add > SIZE_MAX - b->len) {
        PyErr_SetString(PyExc_OverflowError, "buffer overflow");
        return -1;
    }
    size_t need = b->len + add;
    if (need <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap : 256;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2) {
            ncap = need;
            break;
        }
        ncap *= 2;
    }
    uint8_t *p = (uint8_t *)realloc(b->data, ncap);
    if (!p) {
        PyErr_NoMemory();
        return -1;
    }
    b->data = p;
    b->cap = ncap;
    return 0;
}

static int bb_push_bytes(ByteBuf *b, const void *src, size_t n) {
    if (n == 0) return 0;
    if (bb_reserve(b, n) < 0) return -1;
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static int bb_push_zeros(ByteBuf *b, size_t n) {
    if (n == 0) return 0;
    if (bb_reserve(b, n) < 0) return -1;
    memset(b->data + b->len, 0, n);
    b->len += n;
    return 0;
}

static int bb_pad8(ByteBuf *b, size_t unaligned_len) {
    size_t rem = unaligned_len & 7U;
    return rem ? bb_push_zeros(b, 8U - rem) : 0;
}

static int bb_u8(ByteBuf *b, uint8_t v)   { return bb_push_bytes(b, &v, 1); }
static int bb_u16(ByteBuf *b, uint16_t v) { return bb_push_bytes(b, &v, 2); }
static int bb_u32(ByteBuf *b, uint32_t v) { return bb_push_bytes(b, &v, 4); }
static int bb_i32(ByteBuf *b, int32_t v)  { return bb_push_bytes(b, &v, 4); }
static int bb_f32(ByteBuf *b, float v)    { return bb_push_bytes(b, &v, 4); }
static int bb_u64(ByteBuf *b, uint64_t v) { return bb_push_bytes(b, &v, 8); }

/* Validate unified 8-byte aligned extension container framing */
static int validate_ext_buf(const uint8_t *buf, size_t len) {
    if ((len & 7U) != 0) {
        PyErr_SetString(PyExc_ValueError, "ext container not 8-byte aligned");
        return -1;
    }
    size_t pos = 0, count = 0;
    while (pos < len) {
        if (len > UINT32_MAX || ++count > UINT16_MAX) {
            PyErr_SetString(PyExc_ValueError, "extension container exceeds protocol limits");
            return -1;
        }
        if (len - pos < EXT_HDR_BYTES) {
            PyErr_SetString(PyExc_ValueError, "truncated ext header");
            return -1;
        }
        uint16_t sid = rd_u16(buf + pos);
        uint16_t flags = rd_u16(buf + pos + 2);
        uint32_t plen = rd_u32(buf + pos + 4);
        if (sid == 0) {
            PyErr_SetString(PyExc_ValueError, "zero schema_id in ext record");
            return -1;
        }
        if ((flags & ~EXT_FLAG_REQUIRED) != 0) {
            PyErr_SetString(PyExc_ValueError, "invalid flags in ext record");
            return -1;
        }
        size_t pstart = pos + EXT_HDR_BYTES;
        if ((size_t)plen > len - pstart) {
            PyErr_SetString(PyExc_ValueError, "ext payload exceeds container");
            return -1;
        }
        size_t pend = pstart + (size_t)plen;
        size_t rec_len = (size_t)align_up_8((uint64_t)EXT_HDR_BYTES + (uint64_t)plen);
        if (rec_len > len - pos) {
            PyErr_SetString(PyExc_ValueError, "ext padding truncated");
            return -1;
        }
        size_t rec_end = pos + rec_len;
        if (!all_zero(buf + pend, rec_end - pend)) {
            PyErr_SetString(PyExc_ValueError, "non-zero ext padding");
            return -1;
        }
        pos = rec_end;
    }
    return 0;
}

static PyObject *py_iter_ext_records(PyObject *self, PyObject *arg) {
    (void)self;
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) return NULL;
    const uint8_t *buf = (const uint8_t *)view.buf;
    size_t len = (size_t)view.len;
    if (validate_ext_buf(buf, len) < 0) {
        PyBuffer_Release(&view);
        return NULL;
    }
    PyObject *out = PyList_New(0);
    if (!out) {
        PyBuffer_Release(&view);
        return NULL;
    }
    size_t pos = 0;
    while (pos < len) {
        uint16_t sid = rd_u16(buf + pos);
        uint16_t flags = rd_u16(buf + pos + 2);
        uint32_t plen = rd_u32(buf + pos + 4);
        PyObject *pay = PyBytes_FromStringAndSize((const char *)(buf + pos + EXT_HDR_BYTES), (Py_ssize_t)plen);
        if (!pay) {
            Py_DECREF(out);
            PyBuffer_Release(&view);
            return NULL;
        }
        PyObject *tup = Py_BuildValue("(IOkN)",
            (unsigned int)sid,
            (flags & EXT_FLAG_REQUIRED) ? Py_True : Py_False,
            (unsigned long)pos,
            pay);
        if (!tup || PyList_Append(out, tup) < 0) {
            Py_XDECREF(tup);
            Py_DECREF(out);
            PyBuffer_Release(&view);
            return NULL;
        }
        Py_DECREF(tup);
        pos += (size_t)align_up_8((uint64_t)EXT_HDR_BYTES + (uint64_t)plen);
    }
    PyBuffer_Release(&view);
    return out;
}

/* Cursor for C decoders */
typedef struct {
    const uint8_t *buf;
    size_t         len;
    size_t         pos;
} Cur;

static int cur_need(const Cur *c, size_t n) {
    if (n > c->len - c->pos) {
        PyErr_SetString(PyExc_ValueError, "truncated binary record");
        return -1;
    }
    return 0;
}

static int cur_pad8(Cur *c, size_t unaligned) {
    size_t rem = unaligned & 7U;
    if (!rem) return 0;
    size_t pad = 8U - rem;
    if (cur_need(c, pad) < 0) return -1;
    if (!all_zero(c->buf + c->pos, pad)) {
        PyErr_SetString(PyExc_ValueError, "non-zero alignment padding");
        return -1;
    }
    c->pos += pad;
    return 0;
}

static int cur_finish_padded(const Cur *c) {
    size_t rem = c->len - c->pos;
    if (rem >= 8U || !all_zero(c->buf + c->pos, rem)) {
        PyErr_SetString(PyExc_ValueError, "unexpected trailing bytes or non-zero ring padding");
        return -1;
    }
    return 0;
}

static int cur_finish_exact(const Cur *c) {
    if (c->pos != c->len) {
        PyErr_SetString(PyExc_ValueError, "unexpected trailing bytes");
        return -1;
    }
    return 0;
}

static PyObject *cur_u32_list(Cur *c, uint32_t count) {
    if ((uint64_t)count * 4ULL > (uint64_t)(c->len - c->pos)) {
        PyErr_SetString(PyExc_ValueError, "truncated u32 array");
        return NULL;
    }
    PyObject *list = PyList_New((Py_ssize_t)count);
    if (!list) return NULL;
    for (uint32_t i = 0; i < count; ++i) {
        PyObject *v = PyLong_FromUnsignedLong(rd_u32(c->buf + c->pos));
        if (!v) { Py_DECREF(list); return NULL; }
        PyList_SET_ITEM(list, (Py_ssize_t)i, v);
        c->pos += 4;
    }
    return list;
}

static int has_duplicate_u32(const uint8_t *p, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t a = rd_u32(p + (size_t)i * 4U);
        for (uint32_t j = i + 1; j < count; ++j) {
            if (a == rd_u32(p + (size_t)j * 4U)) return 1;
        }
    }
    return 0;
}

static PyObject *call_enum(PyObject *enum_cls, unsigned long val) {
    PyObject *arg = PyLong_FromUnsignedLong(val);
    if (!arg) return NULL;
    PyObject *res = PyObject_CallOneArg(enum_cls, arg);
    Py_DECREF(arg);
    return res;
}

// IntEnum members are singletons. Only cache values accepted by the registered type.
static PyObject *member_enum(PyObject *cls, PyObject **cache, uint8_t value) {
    if (value >= 8) return call_enum(cls, value);
    if (!cache[value]) {
        cache[value] = call_enum(cls, value);
        if (!cache[value]) return NULL;
    }
    return Py_NewRef(cache[value]);
}

static PyObject *make_slot_ref(uint32_t slot, uint32_t gen) {
    return PyObject_CallFunction(G.SlotRef, "II", (unsigned int)slot, (unsigned int)gen);
}

static PyObject *decode_snapshot_ref_ok(Cur *c) {
    if (cur_need(c, 32) < 0) return NULL;
    uint16_t kind = rd_u16(c->buf + c->pos);
    uint8_t sm = c->buf[c->pos + 2];
    uint8_t flags = c->buf[c->pos + 3];
    uint32_t rid = rd_u32(c->buf + c->pos + 4);
    uint32_t rgen = rd_u32(c->buf + c->pos + 8);
    uint32_t res = rd_u32(c->buf + c->pos + 12);
    uint64_t off = rd_u64(c->buf + c->pos + 16);
    uint64_t blen = rd_u64(c->buf + c->pos + 24);
    c->pos += 32;
    if (res != 0 || rgen == 0 || sm > 1U) {
        PyErr_SetString(PyExc_ValueError, "invalid SnapshotRef");
        return NULL;
    }
    if (sm == STORAGE_FIXED_PAGES) {
        if (blen != 0 || off > 0xFFFFFFFFULL) {
            PyErr_SetString(PyExc_ValueError, "invalid FixedPages SnapshotRef");
            return NULL;
        }
    } else if (blen == 0 || off > UINT64_MAX - blen) {
        PyErr_SetString(PyExc_ValueError, "invalid ByteArenaSpans SnapshotRef");
        return NULL;
    }
    PyObject *sm_obj = call_enum(G.StorageMode, sm);
    if (!sm_obj) return NULL;
    return PyObject_CallFunction(G.SnapshotRef, "HNBIIKK",
        (unsigned int)kind, sm_obj, (unsigned int)flags, (unsigned int)rid, (unsigned int)rgen,
        (unsigned long long)off, (unsigned long long)blen);
}

static PyObject *decode_save_target_ok(Cur *c) {
    if (cur_need(c, 32) < 0) return NULL;
    uint16_t kind = rd_u16(c->buf + c->pos);
    uint8_t sm = c->buf[c->pos + 2];
    uint8_t flags = c->buf[c->pos + 3];
    uint32_t rid = rd_u32(c->buf + c->pos + 4);
    uint32_t rgen = rd_u32(c->buf + c->pos + 8);
    uint32_t res = rd_u32(c->buf + c->pos + 12);
    uint64_t off = rd_u64(c->buf + c->pos + 16);
    uint64_t cap = rd_u64(c->buf + c->pos + 24);
    c->pos += 32;
    if (res != 0 || rgen == 0 || sm > 1U) {
        PyErr_SetString(PyExc_ValueError, "invalid SaveTarget");
        return NULL;
    }
    if (sm == STORAGE_FIXED_PAGES) {
        if (cap != 0 || off > 0xFFFFFFFFULL) {
            PyErr_SetString(PyExc_ValueError, "invalid FixedPages SaveTarget");
            return NULL;
        }
    } else if (cap == 0 || off > UINT64_MAX - cap) {
        PyErr_SetString(PyExc_ValueError, "invalid ByteArenaSpans SaveTarget");
        return NULL;
    }
    PyObject *sm_obj = call_enum(G.StorageMode, sm);
    if (!sm_obj) return NULL;
    return PyObject_CallFunction(G.SaveTarget, "HNBIIKK",
        (unsigned int)kind, sm_obj, (unsigned int)flags, (unsigned int)rid, (unsigned int)rgen,
        (unsigned long long)off, (unsigned long long)cap);
}

static PyObject *decode_gen_spec_c(Cur *c) {
    if (cur_need(c, 48) < 0) return NULL;
    uint64_t prompt_len = rd_u64(c->buf + c->pos);
    uint64_t seed = rd_u64(c->buf + c->pos + 8);
    uint32_t max_new = rd_u32(c->buf + c->pos + 16);
    float temp = rd_f32(c->buf + c->pos + 20);
    float top_p = rd_f32(c->buf + c->pos + 24);
    int32_t top_k = rd_i32(c->buf + c->pos + 28);
    uint32_t eos_cnt = rd_u32(c->buf + c->pos + 32);
    uint32_t stop_cnt = rd_u32(c->buf + c->pos + 36);
    uint32_t ext_len = rd_u32(c->buf + c->pos + 40);
    uint32_t res = rd_u32(c->buf + c->pos + 44);
    c->pos += 48;
    if (res != 0 || prompt_len == 0 || !isfinite(temp) || temp < 0.0f ||
        !isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f ||
        top_k < -1 || top_k == 0) {
        PyErr_SetString(PyExc_ValueError, "invalid GenerationSpec header");
        return NULL;
    }
    if ((uint64_t)eos_cnt * 4ULL > (uint64_t)(c->len - c->pos)) {
        PyErr_SetString(PyExc_ValueError, "truncated eos_ids");
        return NULL;
    }
    if (has_duplicate_u32(c->buf + c->pos, eos_cnt)) {
        PyErr_SetString(PyExc_ValueError, "duplicate eos_token_id");
        return NULL;
    }
    PyObject *eos_list = cur_u32_list(c, eos_cnt);
    if (!eos_list) return NULL;

    if ((uint64_t)stop_cnt * 4ULL > (uint64_t)(c->len - c->pos)) {
        Py_DECREF(eos_list);
        PyErr_SetString(PyExc_ValueError, "truncated stop_ids");
        return NULL;
    }
    if (has_duplicate_u32(c->buf + c->pos, stop_cnt)) {
        Py_DECREF(eos_list);
        PyErr_SetString(PyExc_ValueError, "duplicate stop_token_id");
        return NULL;
    }
    PyObject *stop_list = cur_u32_list(c, stop_cnt);
    if (!stop_list) { Py_DECREF(eos_list); return NULL; }

    if (cur_pad8(c, ((size_t)eos_cnt + (size_t)stop_cnt) * 4U) < 0 || cur_need(c, ext_len) < 0 ||
        validate_ext_buf(c->buf + c->pos, ext_len) < 0) {
        Py_DECREF(eos_list);
        Py_DECREF(stop_list);
        return NULL;
    }
    PyObject *ext_b = PyBytes_FromStringAndSize((const char *)(c->buf + c->pos), (Py_ssize_t)ext_len);
    c->pos += ext_len;
    if (!ext_b) { Py_DECREF(eos_list); Py_DECREF(stop_list); return NULL; }

    return PyObject_CallFunction(G.GenerationSpec, "KKIddiNNN",
        (unsigned long long)prompt_len,
        (unsigned long long)seed,
        (unsigned int)max_new,
        (double)temp,
        (double)top_p,
        (int)top_k,
        eos_list,
        stop_list,
        ext_b);
}

/* Interval sorting for disjoint exhaustive ext range validation */
typedef struct { size_t start; size_t end; } Interval;

static int cmp_interval(const void *a, const void *b) {
    const Interval *ia = (const Interval *)a;
    const Interval *ib = (const Interval *)b;
    if (ia->start < ib->start) return -1;
    if (ia->start > ib->start) return 1;
    if (ia->end < ib->end) return -1;
    if (ia->end > ib->end) return 1;
    return 0;
}

static int validate_step_ext_ranges(size_t total_len, size_t step_ext_bytes, Interval *ivs, size_t n_ivs) {
    if ((total_len & 7U) != 0 || (step_ext_bytes & 7U) != 0 || step_ext_bytes > total_len) {
        PyErr_SetString(PyExc_ValueError, "invalid step/total ext alignment");
        return -1;
    }
    qsort(ivs, n_ivs, sizeof(Interval), cmp_interval);
    size_t cursor = 0;
    for (size_t i = 0; i < n_ivs; ++i) {
        if (ivs[i].start < cursor) {
            PyErr_SetString(PyExc_ValueError, "overlapping ext ranges");
            return -1;
        }
        if (ivs[i].start > cursor) {
            PyErr_SetString(PyExc_ValueError, "gap in ext ranges");
            return -1;
        }
        cursor = ivs[i].end;
    }
    if (cursor != total_len) {
        PyErr_SetString(PyExc_ValueError, "ext ranges do not cover total_ext_bytes");
        return -1;
    }
    return 0;
}

/* Decode Tag 1: StepSubmit */
static PyObject *decode_step_submit_buf(const uint8_t *buf, size_t len) {
    if (ensure_ready() < 0) return NULL;
    Cur cur = { buf, len, 0 };
    if (cur_need(&cur, 24) < 0) return NULL;
    uint64_t ticket = rd_u64(cur.buf);
    uint32_t op_count = rd_u32(cur.buf + 8);
    uint32_t has_step = rd_u32(cur.buf + 12);
    uint32_t ext_len = rd_u32(cur.buf + 16);
    uint32_t res = rd_u32(cur.buf + 20);
    cur.pos = 24;
    if (res != 0 || ticket == 0 || has_step > 1U || (op_count == 0 && has_step == 0)) {
        PyErr_SetString(PyExc_ValueError, "invalid StepSubmit header");
        return NULL;
    }

    PyObject *ops_list = PyList_New((Py_ssize_t)op_count);
    if (!ops_list) return NULL;

    for (uint32_t i = 0; i < op_count; ++i) {
        if (cur_need(&cur, 16) < 0) { Py_DECREF(ops_list); return NULL; }
        uint16_t op_tag = rd_u16(cur.buf + cur.pos);
        uint16_t op_flags = rd_u16(cur.buf + cur.pos + 2);
        uint32_t plen = rd_u32(cur.buf + cur.pos + 4);
        uint32_t s_slot = rd_u32(cur.buf + cur.pos + 8);
        uint32_t s_gen = rd_u32(cur.buf + cur.pos + 12);
        cur.pos += 16;
        if (op_flags != 0 || (plen & 7U) != 0 || cur_need(&cur, plen) < 0) {
            Py_DECREF(ops_list);
            PyErr_SetString(PyExc_ValueError, "invalid SlotOp header");
            return NULL;
        }
        Cur oc = { cur.buf + cur.pos, plen, 0 };
        cur.pos += plen;

        PyObject *sref = make_slot_ref(s_slot, s_gen);
        if (!sref) { Py_DECREF(ops_list); return NULL; }
        PyObject *op_obj = NULL;

        if (op_tag == SLOT_OP_ACQUIRE) {
            if (cur_need(&oc, 48) < 0) { Py_DECREF(sref); Py_DECREF(ops_list); return NULL; }
            uint64_t sid = rd_u64(oc.buf);
            uint64_t lo = rd_u64(oc.buf + 8);
            uint64_t hi = rd_u64(oc.buf + 16);
            uint32_t dgen = rd_u32(oc.buf + 24);
            uint32_t oep = rd_u32(oc.buf + 28);
            uint32_t rinc = rd_u32(oc.buf + 32);
            uint32_t rgen = rd_u32(oc.buf + 36);
            uint8_t role_w = oc.buf[40];
            uint8_t aflags = oc.buf[41];
            uint16_t r0 = rd_u16(oc.buf + 42);
            uint32_t r1 = rd_u32(oc.buf + 44);
            oc.pos = 48;
            if (sid == 0 || r0 != 0 || r1 != 0) {
                Py_DECREF(sref); Py_DECREF(ops_list);
                PyErr_SetString(PyExc_ValueError, "invalid Acquire header");
                return NULL;
            }
            PyObject *spec = decode_gen_spec_c(&oc);
            if (!spec || cur_finish_exact(&oc) < 0) {
                Py_XDECREF(spec); Py_DECREF(sref); Py_DECREF(ops_list); return NULL;
            }
            uint8_t req16[16];
            wr_u64(req16, lo);
            wr_u64(req16 + 8, hi);
            PyObject *rid128 = _PyLong_FromByteArray(req16, 16, 1, 0);
            PyObject *att = rid128 ? PyObject_CallFunction(G.AttemptId, "NIIII", rid128, dgen, oep, rinc, rgen) : NULL;
            PyObject *role = call_enum(G.ExecutionRole, role_w);
            if (!att || !role) {
                Py_XDECREF(att); Py_XDECREF(role); Py_DECREF(spec); Py_DECREF(sref); Py_DECREF(ops_list); return NULL;
            }
            op_obj = PyObject_CallFunction(G.AcquireOp, "NKNNBN",
                sref, (unsigned long long)sid, att, role, (unsigned int)aflags, spec);
        } else if (op_tag == SLOT_OP_MAP_PAGES) {
            if (cur_need(&oc, 24) < 0) { Py_DECREF(sref); Py_DECREF(ops_list); return NULL; }
            uint16_t kind = rd_u16(oc.buf);
            uint8_t sm_w = oc.buf[2];
            uint8_t acc_w = oc.buf[3];
            uint32_t rid = rd_u32(oc.buf + 4);
            uint32_t rgen = rd_u32(oc.buf + 8);
            uint32_t fpage = rd_u32(oc.buf + 12);
            uint32_t count = rd_u32(oc.buf + 16);
            uint32_t r0 = rd_u32(oc.buf + 20);
            oc.pos = 24;
            if (r0 != 0 || rgen == 0 || count == 0 || sm_w > 1U || acc_w == 0 || (acc_w & ~3U) != 0) {
                Py_DECREF(sref); Py_DECREF(ops_list);
                PyErr_SetString(PyExc_ValueError, "invalid MapPages header");
                return NULL;
            }
            PyObject *pages_l = NULL;
            PyObject *spans_l = NULL;
            if (sm_w == STORAGE_FIXED_PAGES) {
                pages_l = cur_u32_list(&oc, count);
                if (!pages_l || cur_pad8(&oc, (size_t)count * 4U) < 0) {
                    Py_XDECREF(pages_l); Py_DECREF(sref); Py_DECREF(ops_list); return NULL;
                }
                spans_l = PyList_New(0);
            } else {
                pages_l = PyList_New(0);
                spans_l = PyList_New((Py_ssize_t)count);
                if (spans_l) {
                    for (uint32_t k = 0; k < count; ++k) {
                        if (cur_need(&oc, 24) < 0) {
                            Py_DECREF(spans_l); spans_l = NULL; break;
                        }
                        uint64_t so = rd_u64(oc.buf + oc.pos);
                        uint64_t sc = rd_u64(oc.buf + oc.pos + 8);
                        uint64_t sl = rd_u64(oc.buf + oc.pos + 16);
                        oc.pos += 24;
                        if (sc == 0 || sl > sc || so > UINT64_MAX - sc) {
                            Py_DECREF(spans_l); spans_l = NULL;
                            PyErr_SetString(PyExc_ValueError, "invalid SpanEntry");
                            break;
                        }
                        PyObject *se = PyObject_CallFunction(G.SpanEntry, "KKK",
                            (unsigned long long)so, (unsigned long long)sc, (unsigned long long)sl);
                        if (!se) { Py_DECREF(spans_l); spans_l = NULL; break; }
                        PyList_SET_ITEM(spans_l, (Py_ssize_t)k, se);
                    }
                }
            }
            if (!pages_l || !spans_l || cur_finish_exact(&oc) < 0) {
                Py_XDECREF(pages_l); Py_XDECREF(spans_l); Py_DECREF(sref); Py_DECREF(ops_list); return NULL;
            }
            PyObject *acc = PyObject_CallFunction(G.AccessRights, "OO",
                (acc_w & 1U) ? Py_True : Py_False, (acc_w & 2U) ? Py_True : Py_False);
            PyObject *sm = call_enum(G.StorageMode, sm_w);
            if (!acc || !sm) {
                Py_XDECREF(acc); Py_XDECREF(sm); Py_DECREF(pages_l); Py_DECREF(spans_l);
                Py_DECREF(sref); Py_DECREF(ops_list); return NULL;
            }
            op_obj = PyObject_CallFunction(G.MapPagesOp, "NHIIINNNN",
                sref, (unsigned int)kind, rid, rgen, fpage, acc, sm, pages_l, spans_l);
        } else if (op_tag == SLOT_OP_RESTORE) {
            if (cur_need(&oc, 72) < 0) { Py_DECREF(sref); Py_DECREF(ops_list); return NULL; }
            uint64_t plen_t = rd_u64(oc.buf);
            uint64_t cc = rd_u64(oc.buf + 8);
            uint64_t pr = rd_u64(oc.buf + 16);
            uint64_t rseed = rd_u64(oc.buf + 24);
            uint64_t rstate = rd_u64(oc.buf + 32);
            uint32_t gg = rd_u32(oc.buf + 40);
            uint32_t obud = rd_u32(oc.buf + 44);
            uint32_t ptok_raw = rd_u32(oc.buf + 48);
            float plp_raw = rd_f32(oc.buf + 52);
            uint32_t rflags = rd_u32(oc.buf + 56);
            uint32_t scnt = rd_u32(oc.buf + 60);
            uint32_t hcnt = rd_u32(oc.buf + 64);
            uint32_t rext_len = rd_u32(oc.buf + 68);
            oc.pos = 72;
            if (plen_t == 0 || gg > obud || (rflags & ~15U) != 0) {
                Py_DECREF(sref); Py_DECREF(ops_list);
                PyErr_SetString(PyExc_ValueError, "invalid Restore header");
                return NULL;
            }
            PyObject *snaps = PyList_New((Py_ssize_t)scnt);
            if (!snaps) { Py_DECREF(sref); Py_DECREF(ops_list); return NULL; }
            for (uint32_t k = 0; k < scnt; ++k) {
                PyObject *sr = decode_snapshot_ref_ok(&oc);
                if (!sr) { Py_DECREF(snaps); Py_DECREF(sref); Py_DECREF(ops_list); return NULL; }
                PyList_SET_ITEM(snaps, (Py_ssize_t)k, sr);
            }
            PyObject *htoks = cur_u32_list(&oc, hcnt);
            if (!htoks || cur_pad8(&oc, (size_t)hcnt * 4U) < 0 || cur_need(&oc, rext_len) < 0 ||
                validate_ext_buf(oc.buf + oc.pos, rext_len) < 0) {
                Py_XDECREF(htoks); Py_DECREF(snaps); Py_DECREF(sref); Py_DECREF(ops_list); return NULL;
            }
            PyObject *rext = PyBytes_FromStringAndSize((const char *)(oc.buf + oc.pos), (Py_ssize_t)rext_len);
            oc.pos += rext_len;
            if (!rext || cur_finish_exact(&oc) < 0) {
                Py_XDECREF(rext); Py_DECREF(htoks); Py_DECREF(snaps); Py_DECREF(sref); Py_DECREF(ops_list); return NULL;
            }
            PyObject *ptok_obj;
            if (rflags & RESTORE_HAS_PTOK) {
                ptok_obj = PyLong_FromUnsignedLong(ptok_raw);
            } else {
                if (ptok_raw != 0) {
                    Py_DECREF(rext); Py_DECREF(htoks); Py_DECREF(snaps); Py_DECREF(sref); Py_DECREF(ops_list);
                    PyErr_SetString(PyExc_ValueError, "Restore pending_token without flag");
                    return NULL;
                }
                ptok_obj = Py_NewRef(Py_None);
            }
            PyObject *plp_obj;
            if (rflags & RESTORE_HAS_PSCORE) {
                if (!(rflags & RESTORE_HAS_PTOK) || !isfinite(plp_raw)) {
                    Py_XDECREF(ptok_obj); Py_DECREF(rext); Py_DECREF(htoks); Py_DECREF(snaps); Py_DECREF(sref); Py_DECREF(ops_list);
                    PyErr_SetString(PyExc_ValueError, "Restore invalid pending_logprob");
                    return NULL;
                }
                plp_obj = PyFloat_FromDouble((double)plp_raw);
            } else {
                uint32_t bits;
                memcpy(&bits, &plp_raw, 4);
                if (bits != 0) {
                    Py_XDECREF(ptok_obj); Py_DECREF(rext); Py_DECREF(htoks); Py_DECREF(snaps); Py_DECREF(sref); Py_DECREF(ops_list);
                    PyErr_SetString(PyExc_ValueError, "Restore pending_logprob without flag");
                    return NULL;
                }
                plp_obj = Py_NewRef(Py_None);
            }
            if (!ptok_obj || !plp_obj) {
                Py_XDECREF(ptok_obj); Py_XDECREF(plp_obj); Py_DECREF(rext); Py_DECREF(htoks); Py_DECREF(snaps); Py_DECREF(sref); Py_DECREF(ops_list);
                return NULL;
            }
            op_obj = PyObject_CallFunction(G.RestoreOp, "NKKKIIKKNNOONNN",
                sref,
                (unsigned long long)plen_t, (unsigned long long)cc, (unsigned long long)pr,
                gg, obud, (unsigned long long)rseed, (unsigned long long)rstate,
                ptok_obj, plp_obj,
                (rflags & RESTORE_DROP_STALE) ? Py_True : Py_False,
                (rflags & RESTORE_HANDOFF) ? Py_True : Py_False,
                snaps, htoks, rext);
        } else if (op_tag == SLOT_OP_SAVE) {
            if (cur_need(&oc, 24) < 0) { Py_DECREF(sref); Py_DECREF(ops_list); return NULL; }
            uint64_t pos_v = rd_u64(oc.buf);
            uint32_t sflags = rd_u32(oc.buf + 8);
            uint32_t tcnt = rd_u32(oc.buf + 12);
            uint32_t sext_len = rd_u32(oc.buf + 16);
            uint32_t r0 = rd_u32(oc.buf + 20);
            oc.pos = 24;
            if (r0 != 0 || tcnt == 0 || (sflags & ~SAVE_HANDOFF) != 0) {
                Py_DECREF(sref); Py_DECREF(ops_list);
                PyErr_SetString(PyExc_ValueError, "invalid Save header");
                return NULL;
            }
            PyObject *targets = PyList_New((Py_ssize_t)tcnt);
            if (!targets) { Py_DECREF(sref); Py_DECREF(ops_list); return NULL; }
            for (uint32_t k = 0; k < tcnt; ++k) {
                PyObject *tg = decode_save_target_ok(&oc);
                if (!tg) { Py_DECREF(targets); Py_DECREF(sref); Py_DECREF(ops_list); return NULL; }
                PyList_SET_ITEM(targets, (Py_ssize_t)k, tg);
            }
            if (cur_need(&oc, sext_len) < 0 || validate_ext_buf(oc.buf + oc.pos, sext_len) < 0) {
                Py_DECREF(targets); Py_DECREF(sref); Py_DECREF(ops_list); return NULL;
            }
            PyObject *sext = PyBytes_FromStringAndSize((const char *)(oc.buf + oc.pos), (Py_ssize_t)sext_len);
            oc.pos += sext_len;
            if (!sext || cur_finish_exact(&oc) < 0) {
                Py_XDECREF(sext); Py_DECREF(targets); Py_DECREF(sref); Py_DECREF(ops_list); return NULL;
            }
            op_obj = PyObject_CallFunction(G.SaveOp, "NKONN",
                sref, (unsigned long long)pos_v,
                (sflags & SAVE_HANDOFF) ? Py_True : Py_False,
                targets, sext);
        } else if (op_tag == SLOT_OP_RELEASE) {
            if (cur_need(&oc, 8) < 0) { Py_DECREF(sref); Py_DECREF(ops_list); return NULL; }
            uint32_t rflags = rd_u32(oc.buf);
            uint32_t r0 = rd_u32(oc.buf + 4);
            oc.pos = 8;
            if (r0 != 0 || cur_finish_exact(&oc) < 0) {
                Py_DECREF(sref); Py_DECREF(ops_list);
                PyErr_SetString(PyExc_ValueError, "invalid Release header");
                return NULL;
            }
            op_obj = PyObject_CallFunction(G.ReleaseOp, "NI", sref, rflags);
        } else {
            Py_DECREF(sref);
            Py_DECREF(ops_list);
            PyErr_SetString(PyExc_ValueError, "unknown SlotOp tag");
            return NULL;
        }
        if (!op_obj) { Py_DECREF(ops_list); return NULL; }
        PyList_SET_ITEM(ops_list, (Py_ssize_t)i, op_obj);
    }

    PyObject *step_obj = Py_NewRef(Py_None);
    if (has_step == 1U) {
        Py_DECREF(step_obj);
        if (cur_need(&cur, 48) < 0) { Py_DECREF(ops_list); return NULL; }
        uint16_t mode_w = rd_u16(cur.buf + cur.pos);
        uint16_t spec_w = rd_u16(cur.buf + cur.pos + 2);
        uint32_t mcnt = rd_u32(cur.buf + cur.pos + 4);
        uint32_t trows = rd_u32(cur.buf + cur.pos + 8);
        uint32_t variant = rd_u32(cur.buf + cur.pos + 12);
        uint64_t ctx_cls = rd_u64(cur.buf + cur.pos + 16);
        uint32_t row_bud = rd_u32(cur.buf + cur.pos + 24);
        uint16_t has_width = rd_u16(cur.buf + cur.pos + 28);
        uint16_t width = rd_u16(cur.buf + cur.pos + 30);
        uint32_t tok_cnt = rd_u32(cur.buf + cur.pos + 32);
        uint32_t step_ext_b = rd_u32(cur.buf + cur.pos + 36);
        uint32_t tot_ext_b = rd_u32(cur.buf + cur.pos + 40);
        uint32_t r0 = rd_u32(cur.buf + cur.pos + 44);
        cur.pos += 48;
        if (r0 != 0 || mcnt == 0 || has_width != (width != 0) ||
            (has_width && (mode_w != EXEC_MODE_SPEC_VERIFY || width < 2 || width - 1 > spec_w))) {
            Py_DECREF(ops_list);
            PyErr_SetString(PyExc_ValueError, "invalid StepBatch header");
            return NULL;
        }
        PyObject *mode_obj = call_enum(G.ExecMode, mode_w);
        PyObject *shape_obj = mode_obj ? PyObject_CallFunction(G.StepShape, "NIIKHI",
            mode_obj, mcnt, trows, (unsigned long long)ctx_cls, (unsigned int)spec_w, variant) : NULL;
        if (!shape_obj) { Py_DECREF(ops_list); return NULL; }

        PyObject *members = PyList_New((Py_ssize_t)mcnt);
        Interval *ivs = (Interval *)malloc(((size_t)mcnt + 1U) * sizeof(Interval));
        uint64_t *seen_slots = (uint64_t *)malloc((size_t)mcnt * sizeof(uint64_t));
        if (!members || !ivs || !seen_slots) {
            free(ivs); free(seen_slots); Py_XDECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
            return PyErr_NoMemory();
        }
        size_t n_ivs = 0;
        if (step_ext_b > 0) {
            ivs[n_ivs].start = 0;
            ivs[n_ivs].end = step_ext_b;
            n_ivs++;
        }
        uint64_t max_slot_key = 0;
        for (uint32_t k = 0; k < mcnt; ++k) {
            if (cur_need(&cur, 72) < 0) {
                free(ivs); free(seen_slots); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
                return NULL;
            }
            const uint8_t *mp = cur.buf + cur.pos;
            cur.pos += 72;
            uint32_t mslot = rd_u32(mp);
            uint32_t mgen = rd_u32(mp + 4);
            uint8_t act_w = mp[8];
            uint8_t isrc_w = mp[9];
            uint8_t ck_w = mp[10];
            uint8_t mr0 = mp[11];
            uint16_t msw = rd_u16(mp + 12);
            uint16_t mmaxo = rd_u16(mp + 14);
            uint64_t mpos = rd_u64(mp + 16);
            uint64_t mprot = rd_u64(mp + 24);
            uint64_t ptick = rd_u64(mp + 32);
            uint32_t pslot = rd_u32(mp + 40);
            uint32_t pgen = rd_u32(mp + 44);
            uint32_t mflags = rd_u32(mp + 48);
            uint32_t toff = rd_u32(mp + 52);
            uint32_t tlen = rd_u32(mp + 56);
            uint32_t eoff = rd_u32(mp + 60);
            uint32_t elen = rd_u32(mp + 64);
            uint32_t mr1 = rd_u32(mp + 68);
            if (mr0 != 0 || mr1 != 0 || (mflags & ~MEMBER_ALLOWED_FLAGS) != 0 ||
                (uint64_t)toff + (uint64_t)tlen > (uint64_t)tok_cnt ||
                (eoff & 7U) != 0 || (elen & 7U) != 0 ||
                (uint64_t)eoff + (uint64_t)elen > (uint64_t)tot_ext_b ||
                (elen > 0 && eoff < step_ext_b)) {
                free(ivs); free(seen_slots); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
                PyErr_SetString(PyExc_ValueError, "invalid StepMember fields");
                return NULL;
            }
            uint64_t skey = ((uint64_t)mslot << 32) | mgen;
            for (uint32_t j = 0; skey <= max_slot_key && j < k; ++j) {
                if (seen_slots[j] == skey) {
                    free(ivs); free(seen_slots); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
                    PyErr_SetString(PyExc_ValueError, "duplicate slot_ref in StepBatch");
                    return NULL;
                }
            }
            if (skey > max_slot_key) max_slot_key = skey;
            seen_slots[k] = skey;
            if (elen > 0) {
                ivs[n_ivs].start = eoff;
                ivs[n_ivs].end = eoff + elen;
                n_ivs++;
            }
            PyObject *msref = NULL;
            PyObject *chained_obj = NULL;
            if (isrc_w == INPUT_TOKENS) {
                if (ck_w != 0 || ptick != 0 || pslot != 0 || pgen != 0) {
                    free(ivs); free(seen_slots); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
                    PyErr_SetString(PyExc_ValueError, "Tokens StepMember has chained fields");
                    return NULL;
                }
                chained_obj = Py_NewRef(Py_None);
            } else if (isrc_w == INPUT_CHAINED) {
                if (ck_w == 0 || ptick == 0 || tlen != 0) {
                    free(ivs); free(seen_slots); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
                    PyErr_SetString(PyExc_ValueError, "invalid Chained StepMember");
                    return NULL;
                }
                PyObject *psref = make_slot_ref(pslot, pgen);
                PyObject *ck_obj = member_enum(G.ChainResultKind, G.kinds, ck_w);
                if (!psref || !ck_obj) {
                    Py_XDECREF(psref); Py_XDECREF(ck_obj);
                    free(ivs); free(seen_slots); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
                    return NULL;
                }
                if (pslot == mslot && pgen == mgen) msref = Py_NewRef(psref);
                chained_obj = PyObject_CallFunction(G.ChainedInput, "NKN", psref, (unsigned long long)ptick, ck_obj);
            } else {
                free(ivs); free(seen_slots); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
                PyErr_SetString(PyExc_ValueError, "invalid input_source");
                return NULL;
            }
            if (!msref) msref = make_slot_ref(mslot, mgen);
            PyObject *act_obj = member_enum(G.StepAction, G.actions, act_w);
            PyObject *isrc_obj = member_enum(G.InputSource, G.sources, isrc_w);
            if (!chained_obj || !msref || !act_obj || !isrc_obj) {
                Py_XDECREF(chained_obj); Py_XDECREF(msref); Py_XDECREF(act_obj); Py_XDECREF(isrc_obj);
                free(ivs); free(seen_slots); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
                return NULL;
            }
            PyObject *mobj = PyObject_CallFunction(G.StepMember, "NNNNHHKKIIIII",
                msref, act_obj, isrc_obj, chained_obj,
                (unsigned int)msw, (unsigned int)mmaxo,
                (unsigned long long)mpos, (unsigned long long)mprot,
                mflags, toff, tlen, eoff, elen);
            if (!mobj) {
                free(ivs); free(seen_slots); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
                return NULL;
            }
            PyList_SET_ITEM(members, (Py_ssize_t)k, mobj);
        }
        free(seen_slots);

        PyObject *toks = cur_u32_list(&cur, tok_cnt);
        if (!toks || cur_pad8(&cur, (size_t)tok_cnt * 4U) < 0 || cur_need(&cur, tot_ext_b) < 0 ||
            validate_ext_buf(cur.buf + cur.pos, tot_ext_b) < 0 ||
            validate_step_ext_ranges(tot_ext_b, step_ext_b, ivs, n_ivs) < 0) {
            free(ivs); Py_XDECREF(toks); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
            return NULL;
        }
        /* Also validate each individual slice's framing */
        for (size_t j = 0; j < n_ivs; ++j) {
            if (validate_ext_buf(cur.buf + cur.pos + ivs[j].start, ivs[j].end - ivs[j].start) < 0) {
                free(ivs); Py_DECREF(toks); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list);
                return NULL;
            }
        }
        free(ivs);

        PyObject *step_ext_obj = PyBytes_FromStringAndSize((const char *)(cur.buf + cur.pos), (Py_ssize_t)tot_ext_b);
        cur.pos += tot_ext_b;
        if (!step_ext_obj) { Py_DECREF(toks); Py_DECREF(members); Py_DECREF(shape_obj); Py_DECREF(ops_list); return NULL; }
        PyObject *vw = has_width ? PyLong_FromLong(width) : Py_NewRef(Py_None);
        step_obj = PyObject_CallFunction(G.StepBatch, "NINNNIN",
            shape_obj, row_bud, vw, members, toks, step_ext_b, step_ext_obj);
        if (!step_obj) { Py_DECREF(ops_list); return NULL; }
    }

    if (cur_need(&cur, ext_len) < 0 || validate_ext_buf(cur.buf + cur.pos, ext_len) < 0) {
        Py_DECREF(step_obj); Py_DECREF(ops_list); return NULL;
    }
    PyObject *sub_ext = PyBytes_FromStringAndSize((const char *)(cur.buf + cur.pos), (Py_ssize_t)ext_len);
    cur.pos += ext_len;
    if (!sub_ext || cur_finish_padded(&cur) < 0) {
        Py_XDECREF(sub_ext); Py_DECREF(step_obj); Py_DECREF(ops_list); return NULL;
    }
    return PyObject_CallFunction(G.StepSubmit, "KNNN",
        (unsigned long long)ticket, ops_list, step_obj, sub_ext);
}

static PyObject *py_decode_step_submit(PyObject *self, PyObject *arg) {
    (void)self;
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) return NULL;
    PyObject *res = decode_step_submit_buf((const uint8_t *)view.buf, (size_t)view.len);
    PyBuffer_Release(&view);
    return res;
}

static PyObject *py_tp_shm_decode_req(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long base_addr, seq = 0;
    unsigned int req_len;
    if (!PyArg_ParseTuple(args, "KI|K", &base_addr, &req_len, &seq)) return NULL;
    const uint8_t *base = (const uint8_t *)(uintptr_t)base_addr;
    const TpShmHeader *hdr = (const TpShmHeader *)base;
    if ((uint64_t)req_len > (uint64_t)hdr->req_cap) {
        PyErr_SetString(PyExc_ValueError, "req_len exceeds SWMR TP SHM req_cap");
        return NULL;
    }
    const TpShmReqCtl *ctl = (const TpShmReqCtl *)(base + 64);
    const uint64_t published = atomic_load_explicit(&ctl->req_seq, memory_order_acquire);
    if (PyTuple_GET_SIZE(args) == 2) seq = published;
    if (!seq || seq > published || published - seq > (hdr->req_slot_stride != 0)) {
        PyErr_SetString(PyExc_ValueError, "unavailable SWMR request sequence");
        return NULL;
    }
    const uint64_t lane = hdr->req_slot_stride ? seq & 1ULL : 0;
    if (req_len != (lane ? ctl->slot1_req_len : ctl->req_len)) {
        PyErr_SetString(PyExc_ValueError, "SWMR request length mismatch");
        return NULL;
    }
    return decode_step_submit_buf(base + hdr->req_data_off + lane * hdr->req_slot_stride,
                                  (size_t)req_len);
}

/* Helper attribute extractors */
static int get_u64_attr(PyObject *obj, const char *name, uint64_t *out) {
    PyObject *v = PyObject_GetAttrString(obj, name);
    if (!v) return -1;
    unsigned long long x = PyLong_AsUnsignedLongLong(v);
    Py_DECREF(v);
    if (x == (unsigned long long)-1 && PyErr_Occurred()) return -1;
    *out = (uint64_t)x;
    return 0;
}

static int get_u32_attr(PyObject *obj, const char *name, uint32_t *out) {
    uint64_t x = 0;
    if (get_u64_attr(obj, name, &x) < 0) return -1;
    if (x > 0xFFFFFFFFULL) { PyErr_SetString(PyExc_OverflowError, name); return -1; }
    *out = (uint32_t)x;
    return 0;
}

static int get_i32_attr(PyObject *obj, const char *name, int32_t *out) {
    PyObject *v = PyObject_GetAttrString(obj, name);
    if (!v) return -1;
    long x = PyLong_AsLong(v);
    Py_DECREF(v);
    if (x == -1 && PyErr_Occurred()) return -1;
    if (x < INT32_MIN || x > INT32_MAX) { PyErr_SetString(PyExc_OverflowError, name); return -1; }
    *out = (int32_t)x;
    return 0;
}

static int get_f32_attr(PyObject *obj, const char *name, float *out) {
    PyObject *v = PyObject_GetAttrString(obj, name);
    if (!v) return -1;
    double x = PyFloat_AsDouble(v);
    Py_DECREF(v);
    if (x == -1.0 && PyErr_Occurred()) return -1;
    if (!isfinite(x)) { PyErr_SetString(PyExc_ValueError, "non-finite float"); return -1; }
    *out = (float)x;
    return 0;
}

static int get_bool_attr(PyObject *obj, const char *name, int *out) {
    PyObject *v = PyObject_GetAttrString(obj, name);
    if (!v) return -1;
    int t = PyObject_IsTrue(v);
    Py_DECREF(v);
    if (t < 0) return -1;
    *out = t;
    return 0;
}

static int push_u32_pylist(ByteBuf *b, PyObject *seq, size_t *out_count) {
    PyObject *fast = PySequence_Fast(seq, "expected sequence of u32");
    if (!fast) return -1;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    if (bb_reserve(b, (size_t)n * 4U) < 0) { Py_DECREF(fast); return -1; }
    for (Py_ssize_t i = 0; i < n; ++i) {
        unsigned long x = PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(fast, i));
        if (x == (unsigned long)-1 && PyErr_Occurred()) { Py_DECREF(fast); return -1; }
        if (x > 0xFFFFFFFFUL) { Py_DECREF(fast); PyErr_SetString(PyExc_OverflowError, "u32"); return -1; }
        uint32_t v = (uint32_t)x;
        memcpy(b->data + b->len, &v, 4);
        b->len += 4;
    }
    Py_DECREF(fast);
    *out_count = (size_t)n;
    return 0;
}

static int encode_gen_spec_c(ByteBuf *b, PyObject *spec) {
    uint64_t plen = 0, seed = 0;
    uint32_t max_new = 0;
    float temp = 0.0f, top_p = 1.0f;
    int32_t top_k = -1;
    if (get_u64_attr(spec, "prompt_len", &plen) < 0 ||
        get_u64_attr(spec, "seed", &seed) < 0 ||
        get_u32_attr(spec, "max_new_tokens", &max_new) < 0 ||
        get_f32_attr(spec, "temperature", &temp) < 0 ||
        get_f32_attr(spec, "top_p", &top_p) < 0 ||
        get_i32_attr(spec, "top_k", &top_k) < 0) return -1;
    if (plen == 0 || temp < 0.0f || top_p <= 0.0f || top_p > 1.0f || top_k < -1 || top_k == 0) {
        PyErr_SetString(PyExc_ValueError, "invalid GenerationSpec");
        return -1;
    }
    PyObject *eos = PyObject_GetAttrString(spec, "eos_token_ids");
    PyObject *stops = PyObject_GetAttrString(spec, "stop_token_ids");
    PyObject *ext = PyObject_GetAttrString(spec, "ext");
    if (!eos || !stops || !ext) { Py_XDECREF(eos); Py_XDECREF(stops); Py_XDECREF(ext); return -1; }
    Py_buffer ext_buf;
    if (PyObject_GetBuffer(ext, &ext_buf, PyBUF_SIMPLE) < 0) {
        Py_DECREF(eos); Py_DECREF(stops); Py_DECREF(ext); return -1;
    }
    if (validate_ext_buf((const uint8_t *)ext_buf.buf, (size_t)ext_buf.len) < 0) {
        PyBuffer_Release(&ext_buf); Py_DECREF(eos); Py_DECREF(stops); Py_DECREF(ext); return -1;
    }
    Py_ssize_t eos_n = PySequence_Length(eos);
    Py_ssize_t stop_n = PySequence_Length(stops);
    if (eos_n < 0 || stop_n < 0) {
        PyBuffer_Release(&ext_buf); Py_DECREF(eos); Py_DECREF(stops); Py_DECREF(ext); return -1;
    }
    int rc = 0;
    rc |= bb_u64(b, plen);
    rc |= bb_u64(b, seed);
    rc |= bb_u32(b, max_new);
    rc |= bb_f32(b, temp);
    rc |= bb_f32(b, top_p);
    rc |= bb_i32(b, top_k);
    rc |= bb_u32(b, (uint32_t)eos_n);
    rc |= bb_u32(b, (uint32_t)stop_n);
    rc |= bb_u32(b, (uint32_t)ext_buf.len);
    rc |= bb_u32(b, 0);
    size_t c1 = 0, c2 = 0;
    if (rc == 0) {
        size_t eos_start = b->len;
        rc = push_u32_pylist(b, eos, &c1);
        if (rc == 0 && has_duplicate_u32(b->data + eos_start, (uint32_t)c1)) {
            PyErr_SetString(PyExc_ValueError, "duplicate eos_token_id");
            rc = -1;
        }
    }
    if (rc == 0) {
        size_t stop_start = b->len;
        rc = push_u32_pylist(b, stops, &c2);
        if (rc == 0 && has_duplicate_u32(b->data + stop_start, (uint32_t)c2)) {
            PyErr_SetString(PyExc_ValueError, "duplicate stop_token_id");
            rc = -1;
        }
    }
    if (rc == 0) rc = bb_pad8(b, (c1 + c2) * 4U);
    if (rc == 0) rc = bb_push_bytes(b, ext_buf.buf, (size_t)ext_buf.len);
    PyBuffer_Release(&ext_buf);
    Py_DECREF(eos);
    Py_DECREF(stops);
    Py_DECREF(ext);
    return rc;
}

static int encode_snapshot_ref_c(ByteBuf *b, PyObject *s) {
    uint32_t kind = 0, sm = 0, flags = 0, rid = 0, rgen = 0;
    uint64_t off = 0, blen = 0;
    if (get_u32_attr(s, "kind", &kind) < 0 ||
        get_u32_attr(s, "storage_mode", &sm) < 0 ||
        get_u32_attr(s, "flags", &flags) < 0 ||
        get_u32_attr(s, "region_id", &rid) < 0 ||
        get_u32_attr(s, "region_gen", &rgen) < 0 ||
        get_u64_attr(s, "offset", &off) < 0 ||
        get_u64_attr(s, "byte_len", &blen) < 0) return -1;
    if (rgen == 0 || sm > 1U) { PyErr_SetString(PyExc_ValueError, "invalid SnapshotRef"); return -1; }
    int rc = 0;
    rc |= bb_u16(b, (uint16_t)kind);
    rc |= bb_u8(b, (uint8_t)sm);
    rc |= bb_u8(b, (uint8_t)flags);
    rc |= bb_u32(b, rid);
    rc |= bb_u32(b, rgen);
    rc |= bb_u32(b, 0);
    rc |= bb_u64(b, off);
    rc |= bb_u64(b, blen);
    return rc;
}

static int encode_save_target_c(ByteBuf *b, PyObject *t) {
    uint32_t kind = 0, sm = 0, flags = 0, rid = 0, rgen = 0;
    uint64_t off = 0, cap = 0;
    if (get_u32_attr(t, "kind", &kind) < 0 ||
        get_u32_attr(t, "storage_mode", &sm) < 0 ||
        get_u32_attr(t, "flags", &flags) < 0 ||
        get_u32_attr(t, "region_id", &rid) < 0 ||
        get_u32_attr(t, "region_gen", &rgen) < 0 ||
        get_u64_attr(t, "offset", &off) < 0 ||
        get_u64_attr(t, "capacity", &cap) < 0) return -1;
    if (rgen == 0 || sm > 1U) { PyErr_SetString(PyExc_ValueError, "invalid SaveTarget"); return -1; }
    int rc = 0;
    rc |= bb_u16(b, (uint16_t)kind);
    rc |= bb_u8(b, (uint8_t)sm);
    rc |= bb_u8(b, (uint8_t)flags);
    rc |= bb_u32(b, rid);
    rc |= bb_u32(b, rgen);
    rc |= bb_u32(b, 0);
    rc |= bb_u64(b, off);
    rc |= bb_u64(b, cap);
    return rc;
}

static int encode_step_submit_into(ByteBuf *b, PyObject *submit) {
    if (ensure_ready() < 0) return -1;
    uint64_t ticket = 0;
    if (get_u64_attr(submit, "ticket", &ticket) < 0) return -1;
    if (ticket == 0) { PyErr_SetString(PyExc_ValueError, "StepSubmit ticket must be non-zero"); return -1; }
    PyObject *ops = PyObject_GetAttrString(submit, "ops");
    PyObject *step = PyObject_GetAttrString(submit, "step");
    PyObject *ext = PyObject_GetAttrString(submit, "ext");
    if (!ops || !step || !ext) { Py_XDECREF(ops); Py_XDECREF(step); Py_XDECREF(ext); return -1; }
    PyObject *ops_fast = PySequence_Fast(ops, "ops must be a sequence");
    Py_DECREF(ops);
    if (!ops_fast) { Py_DECREF(step); Py_DECREF(ext); return -1; }
    Py_buffer ext_buf;
    if (PyObject_GetBuffer(ext, &ext_buf, PyBUF_SIMPLE) < 0) {
        Py_DECREF(ops_fast); Py_DECREF(step); Py_DECREF(ext); return -1;
    }
    if (validate_ext_buf((const uint8_t *)ext_buf.buf, (size_t)ext_buf.len) < 0) {
        PyBuffer_Release(&ext_buf); Py_DECREF(ops_fast); Py_DECREF(step); Py_DECREF(ext); return -1;
    }
    Py_ssize_t op_cnt = PySequence_Fast_GET_SIZE(ops_fast);
    int has_step = (step != Py_None);
    if (op_cnt == 0 && !has_step) {
        PyBuffer_Release(&ext_buf); Py_DECREF(ops_fast); Py_DECREF(step); Py_DECREF(ext);
        PyErr_SetString(PyExc_ValueError, "StepSubmit requires ops or step");
        return -1;
    }

    int rc = 0;
    rc |= bb_u64(b, ticket);
    rc |= bb_u32(b, (uint32_t)op_cnt);
    rc |= bb_u32(b, (uint32_t)has_step);
    rc |= bb_u32(b, (uint32_t)ext_buf.len);
    rc |= bb_u32(b, 0);

    for (Py_ssize_t i = 0; i < op_cnt && rc == 0; ++i) {
        PyObject *op = PySequence_Fast_GET_ITEM(ops_fast, i);
        PyObject *sref = PyObject_GetAttrString(op, "slot_ref");
        if (!sref) { rc = -1; break; }
        uint32_t s_slot = 0, s_gen = 0;
        if (get_u32_attr(sref, "slot", &s_slot) < 0 || get_u32_attr(sref, "generation", &s_gen) < 0) {
            Py_DECREF(sref); rc = -1; break;
        }
        Py_DECREF(sref);

        uint16_t tag = 0;
        if (PyObject_IsInstance(op, G.AcquireOp) == 1) tag = SLOT_OP_ACQUIRE;
        else if (PyObject_IsInstance(op, G.MapPagesOp) == 1) tag = SLOT_OP_MAP_PAGES;
        else if (PyObject_IsInstance(op, G.RestoreOp) == 1) tag = SLOT_OP_RESTORE;
        else if (PyObject_IsInstance(op, G.SaveOp) == 1) tag = SLOT_OP_SAVE;
        else if (PyObject_IsInstance(op, G.ReleaseOp) == 1) tag = SLOT_OP_RELEASE;
        else { PyErr_SetString(PyExc_TypeError, "unknown SlotOp"); rc = -1; break; }

        rc |= bb_u16(b, tag);
        rc |= bb_u16(b, 0);
        size_t len_pos = b->len;
        rc |= bb_u32(b, 0);
        rc |= bb_u32(b, s_slot);
        rc |= bb_u32(b, s_gen);
        size_t pstart = b->len;
        if (rc != 0) break;

        if (tag == SLOT_OP_ACQUIRE) {
            uint64_t sid = 0;
            uint32_t role = 0, aflags = 0;
            if (get_u64_attr(op, "stream_id", &sid) < 0 ||
                get_u32_attr(op, "role", &role) < 0 ||
                get_u32_attr(op, "flags", &aflags) < 0 || sid == 0) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid AcquireOp");
                rc = -1; break;
            }
            PyObject *att = PyObject_GetAttrString(op, "attempt");
            PyObject *spec = PyObject_GetAttrString(op, "spec");
            if (!att || !spec) { Py_XDECREF(att); Py_XDECREF(spec); rc = -1; break; }
            PyObject *rid_obj = PyObject_GetAttrString(att, "request_id");
            uint32_t dgen = 0, oep = 0, rinc = 0, rgen = 0;
            uint8_t req16[16];
            if (!rid_obj || _PyLong_AsByteArray((PyLongObject *)rid_obj, req16, 16, 1, 0) < 0 ||
                get_u32_attr(att, "dispatch_gen", &dgen) < 0 ||
                get_u32_attr(att, "output_epoch", &oep) < 0 ||
                get_u32_attr(att, "replica_incarnation", &rinc) < 0 ||
                get_u32_attr(att, "role_gen", &rgen) < 0) {
                Py_XDECREF(rid_obj); Py_DECREF(att); Py_DECREF(spec); rc = -1; break;
            }
            Py_DECREF(rid_obj);
            Py_DECREF(att);
            rc |= bb_u64(b, sid);
            rc |= bb_push_bytes(b, req16, 16);
            rc |= bb_u32(b, dgen);
            rc |= bb_u32(b, oep);
            rc |= bb_u32(b, rinc);
            rc |= bb_u32(b, rgen);
            rc |= bb_u8(b, (uint8_t)role);
            rc |= bb_u8(b, (uint8_t)aflags);
            rc |= bb_u16(b, 0);
            rc |= bb_u32(b, 0);
            if (rc == 0) rc = encode_gen_spec_c(b, spec);
            Py_DECREF(spec);
        } else if (tag == SLOT_OP_MAP_PAGES) {
            uint32_t kind = 0, sm = 0, rid = 0, rgen = 0, fpage = 0;
            int ar = 0, aw = 0;
            PyObject *acc = PyObject_GetAttrString(op, "access");
            if (!acc || get_bool_attr(acc, "read", &ar) < 0 || get_bool_attr(acc, "write", &aw) < 0) {
                Py_XDECREF(acc); rc = -1; break;
            }
            Py_DECREF(acc);
            if (get_u32_attr(op, "kind", &kind) < 0 ||
                get_u32_attr(op, "storage_mode", &sm) < 0 ||
                get_u32_attr(op, "region_id", &rid) < 0 ||
                get_u32_attr(op, "region_gen", &rgen) < 0 ||
                get_u32_attr(op, "first_page", &fpage) < 0 || rgen == 0 || (!ar && !aw)) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid MapPagesOp");
                rc = -1; break;
            }
            uint8_t acc_w = (uint8_t)((ar ? 1U : 0U) | (aw ? 2U : 0U));
            if (sm == STORAGE_FIXED_PAGES) {
                PyObject *pages = PyObject_GetAttrString(op, "pages");
                if (!pages) { rc = -1; break; }
                Py_ssize_t cnt = PySequence_Length(pages);
                if (cnt <= 0) { Py_DECREF(pages); PyErr_SetString(PyExc_ValueError, "empty pages"); rc = -1; break; }
                rc |= bb_u16(b, (uint16_t)kind);
                rc |= bb_u8(b, (uint8_t)sm);
                rc |= bb_u8(b, acc_w);
                rc |= bb_u32(b, rid);
                rc |= bb_u32(b, rgen);
                rc |= bb_u32(b, fpage);
                rc |= bb_u32(b, (uint32_t)cnt);
                rc |= bb_u32(b, 0);
                size_t pushed = 0;
                if (rc == 0) rc = push_u32_pylist(b, pages, &pushed);
                if (rc == 0) rc = bb_pad8(b, pushed * 4U);
                Py_DECREF(pages);
            } else {
                PyObject *spans = PyObject_GetAttrString(op, "spans");
                PyObject *sf = spans ? PySequence_Fast(spans, "spans") : NULL;
                Py_XDECREF(spans);
                if (!sf) { rc = -1; break; }
                Py_ssize_t cnt = PySequence_Fast_GET_SIZE(sf);
                if (cnt <= 0) { Py_DECREF(sf); PyErr_SetString(PyExc_ValueError, "empty spans"); rc = -1; break; }
                rc |= bb_u16(b, (uint16_t)kind);
                rc |= bb_u8(b, (uint8_t)sm);
                rc |= bb_u8(b, acc_w);
                rc |= bb_u32(b, rid);
                rc |= bb_u32(b, rgen);
                rc |= bb_u32(b, fpage);
                rc |= bb_u32(b, (uint32_t)cnt);
                rc |= bb_u32(b, 0);
                for (Py_ssize_t k = 0; k < cnt && rc == 0; ++k) {
                    PyObject *sp = PySequence_Fast_GET_ITEM(sf, k);
                    uint64_t so = 0, sc = 0, sl = 0;
                    if (get_u64_attr(sp, "offset", &so) < 0 || get_u64_attr(sp, "capacity", &sc) < 0 ||
                        get_u64_attr(sp, "len", &sl) < 0 || sc == 0 || sl > sc || so > UINT64_MAX - sc) {
                        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid SpanEntry");
                        rc = -1; break;
                    }
                    rc |= bb_u64(b, so);
                    rc |= bb_u64(b, sc);
                    rc |= bb_u64(b, sl);
                }
                Py_DECREF(sf);
            }
        } else if (tag == SLOT_OP_RESTORE) {
            uint64_t plen_t = 0, cc = 0, pr = 0, rseed = 0, rstate = 0;
            uint32_t gg = 0, obud = 0;
            int drop_st = 0, handoff = 0;
            if (get_u64_attr(op, "prompt_len", &plen_t) < 0 ||
                get_u64_attr(op, "cursor_c", &cc) < 0 ||
                get_u64_attr(op, "protected_r", &pr) < 0 ||
                get_u64_attr(op, "rng_seed", &rseed) < 0 ||
                get_u64_attr(op, "rng_state", &rstate) < 0 ||
                get_u32_attr(op, "generated_g", &gg) < 0 ||
                get_u32_attr(op, "original_budget", &obud) < 0 ||
                get_bool_attr(op, "drop_stale_mappings", &drop_st) < 0 ||
                get_bool_attr(op, "handoff", &handoff) < 0) { rc = -1; break; }
            PyObject *ptok_o = PyObject_GetAttrString(op, "pending_token");
            PyObject *plp_o = PyObject_GetAttrString(op, "pending_logprob");
            PyObject *snaps_o = PyObject_GetAttrString(op, "snapshots");
            PyObject *htoks_o = PyObject_GetAttrString(op, "history_tokens");
            PyObject *rext_o = PyObject_GetAttrString(op, "ext");
            if (!ptok_o || !plp_o || !snaps_o || !htoks_o || !rext_o) {
                Py_XDECREF(ptok_o); Py_XDECREF(plp_o); Py_XDECREF(snaps_o); Py_XDECREF(htoks_o); Py_XDECREF(rext_o);
                rc = -1; break;
            }
            uint32_t rflags = (drop_st ? RESTORE_DROP_STALE : 0U) | (handoff ? RESTORE_HANDOFF : 0U);
            uint32_t ptok_v = 0;
            float plp_v = 0.0f;
            if (ptok_o != Py_None) {
                rflags |= RESTORE_HAS_PTOK;
                ptok_v = (uint32_t)PyLong_AsUnsignedLong(ptok_o);
                if (PyErr_Occurred()) rc = -1;
            }
            if (rc == 0 && plp_o != Py_None) {
                rflags |= RESTORE_HAS_PSCORE;
                double d = PyFloat_AsDouble(plp_o);
                if (PyErr_Occurred() || !isfinite(d)) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "non-finite"); rc = -1; }
                plp_v = (float)d;
            }
            Py_buffer rbuf;
            int got_rbuf = 0;
            if (rc == 0) {
                if (PyObject_GetBuffer(rext_o, &rbuf, PyBUF_SIMPLE) < 0) rc = -1;
                else {
                    got_rbuf = 1;
                    if (validate_ext_buf((const uint8_t *)rbuf.buf, (size_t)rbuf.len) < 0) rc = -1;
                }
            }
            PyObject *sf = (rc == 0) ? PySequence_Fast(snaps_o, "snapshots") : NULL;
            Py_ssize_t hcnt = (rc == 0) ? PySequence_Length(htoks_o) : -1;
            if (rc == 0 && (!sf || hcnt < 0)) rc = -1;
            if (rc == 0) {
                Py_ssize_t scnt = PySequence_Fast_GET_SIZE(sf);
                rc |= bb_u64(b, plen_t);
                rc |= bb_u64(b, cc);
                rc |= bb_u64(b, pr);
                rc |= bb_u64(b, rseed);
                rc |= bb_u64(b, rstate);
                rc |= bb_u32(b, gg);
                rc |= bb_u32(b, obud);
                rc |= bb_u32(b, ptok_v);
                rc |= bb_f32(b, plp_v);
                rc |= bb_u32(b, rflags);
                rc |= bb_u32(b, (uint32_t)scnt);
                rc |= bb_u32(b, (uint32_t)hcnt);
                rc |= bb_u32(b, (uint32_t)rbuf.len);
                for (Py_ssize_t k = 0; k < scnt && rc == 0; ++k) {
                    rc = encode_snapshot_ref_c(b, PySequence_Fast_GET_ITEM(sf, k));
                }
                size_t pushed = 0;
                if (rc == 0) rc = push_u32_pylist(b, htoks_o, &pushed);
                if (rc == 0) rc = bb_pad8(b, pushed * 4U);
                if (rc == 0) rc = bb_push_bytes(b, rbuf.buf, (size_t)rbuf.len);
            }
            if (got_rbuf) PyBuffer_Release(&rbuf);
            Py_XDECREF(sf);
            Py_DECREF(ptok_o); Py_DECREF(plp_o); Py_DECREF(snaps_o); Py_DECREF(htoks_o); Py_DECREF(rext_o);
        } else if (tag == SLOT_OP_SAVE) {
            uint64_t pos_v = 0;
            int handoff = 0;
            if (get_u64_attr(op, "position", &pos_v) < 0 || get_bool_attr(op, "handoff", &handoff) < 0) { rc = -1; break; }
            PyObject *tg_o = PyObject_GetAttrString(op, "targets");
            PyObject *sext_o = PyObject_GetAttrString(op, "ext");
            if (!tg_o || !sext_o) { Py_XDECREF(tg_o); Py_XDECREF(sext_o); rc = -1; break; }
            PyObject *tf = PySequence_Fast(tg_o, "targets");
            Py_DECREF(tg_o);
            Py_buffer sbuf;
            if (!tf || PyObject_GetBuffer(sext_o, &sbuf, PyBUF_SIMPLE) < 0) {
                Py_XDECREF(tf); Py_DECREF(sext_o); rc = -1; break;
            }
            Py_ssize_t tcnt = PySequence_Fast_GET_SIZE(tf);
            if (tcnt <= 0 || validate_ext_buf((const uint8_t *)sbuf.buf, (size_t)sbuf.len) < 0) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "empty Save targets");
                PyBuffer_Release(&sbuf); Py_DECREF(tf); Py_DECREF(sext_o); rc = -1; break;
            }
            rc |= bb_u64(b, pos_v);
            rc |= bb_u32(b, handoff ? SAVE_HANDOFF : 0U);
            rc |= bb_u32(b, (uint32_t)tcnt);
            rc |= bb_u32(b, (uint32_t)sbuf.len);
            rc |= bb_u32(b, 0);
            for (Py_ssize_t k = 0; k < tcnt && rc == 0; ++k) {
                rc = encode_save_target_c(b, PySequence_Fast_GET_ITEM(tf, k));
            }
            if (rc == 0) rc = bb_push_bytes(b, sbuf.buf, (size_t)sbuf.len);
            PyBuffer_Release(&sbuf);
            Py_DECREF(tf);
            Py_DECREF(sext_o);
        } else { /* RELEASE */
            uint32_t rflags = 0;
            if (get_u32_attr(op, "flags", &rflags) < 0) { rc = -1; break; }
            rc |= bb_u32(b, rflags);
            rc |= bb_u32(b, 0);
        }

        if (rc == 0) {
            uint32_t plen = (uint32_t)(b->len - pstart);
            wr_u32(b->data + len_pos, plen);
        }
    }

    if (rc == 0 && has_step) {
        PyObject *shape = PyObject_GetAttrString(step, "shape");
        PyObject *mems = PyObject_GetAttrString(step, "members");
        PyObject *toks = PyObject_GetAttrString(step, "tokens");
        PyObject *sext = PyObject_GetAttrString(step, "ext");
        if (!shape || !mems || !toks || !sext) {
            Py_XDECREF(shape); Py_XDECREF(mems); Py_XDECREF(toks); Py_XDECREF(sext);
            rc = -1;
        } else {
            uint32_t mode = 0, sw = 0, mc = 0, tr = 0, var = 0, rbud = 0, s_ext_b = 0;
            PyObject *vw = PyObject_GetAttrString(step, "verify_width");
            int has_width = vw && vw != Py_None;
            long width = has_width ? PyLong_AsLong(vw) : 0;
            if (!vw || PyErr_Occurred()) rc = -1;
            Py_XDECREF(vw);
            uint64_t ctx = 0;
            PyObject *mf = PySequence_Fast(mems, "members");
            Py_ssize_t tok_cnt = PySequence_Length(toks);
            Py_buffer sbuf;
            int got_sbuf = 0;
            if (!mf || tok_cnt < 0 || PyObject_GetBuffer(sext, &sbuf, PyBUF_SIMPLE) < 0) rc = -1;
            else got_sbuf = 1;
            if (rc == 0 && (
                get_u32_attr(shape, "mode", &mode) < 0 ||
                get_u32_attr(shape, "spec_width", &sw) < 0 ||
                get_u32_attr(shape, "member_count", &mc) < 0 ||
                get_u32_attr(shape, "token_rows", &tr) < 0 ||
                get_u32_attr(shape, "variant", &var) < 0 ||
                get_u64_attr(shape, "context_class", &ctx) < 0 ||
                get_u32_attr(step, "physical_row_budget", &rbud) < 0 ||
                sw > UINT16_MAX || (has_width && (mode != EXEC_MODE_SPEC_VERIFY || width < 2 ||
                    width > UINT16_MAX || width - 1 > sw)) ||
                get_u32_attr(step, "step_ext_bytes", &s_ext_b) < 0 ||
                s_ext_b > (size_t)sbuf.len ||
                validate_ext_buf((const uint8_t *)sbuf.buf, (size_t)sbuf.len) < 0 ||
                validate_ext_buf((const uint8_t *)sbuf.buf, s_ext_b) < 0 ||
                (Py_ssize_t)mc != PySequence_Fast_GET_SIZE(mf) || mc == 0)) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid StepBatch");
                rc = -1;
            }
            if (rc == 0) {
                rc |= bb_u16(b, (uint16_t)mode);
                rc |= bb_u16(b, (uint16_t)sw);
                rc |= bb_u32(b, mc);
                rc |= bb_u32(b, tr);
                rc |= bb_u32(b, var);
                rc |= bb_u64(b, ctx);
                rc |= bb_u32(b, rbud);
                rc |= bb_u16(b, (uint16_t)has_width);
                rc |= bb_u16(b, (uint16_t)width);
                rc |= bb_u32(b, (uint32_t)tok_cnt);
                rc |= bb_u32(b, s_ext_b);
                rc |= bb_u32(b, (uint32_t)sbuf.len);
                rc |= bb_u32(b, 0);
                Interval *ivs = NULL;
                size_t n_ivs = 0;
                if (sbuf.len > s_ext_b) {
                    ivs = malloc(((size_t)mc + 1) * sizeof(*ivs));
                    if (!ivs) { PyErr_NoMemory(); rc = -1; }
                    else if (s_ext_b) ivs[n_ivs++] = (Interval){0, s_ext_b};
                }
                for (uint32_t k = 0; k < mc && rc == 0; ++k) {
                    PyObject *m = PySequence_Fast_GET_ITEM(mf, k);
                    PyObject *msref = PyObject_GetAttrString(m, "slot_ref");
                    PyObject *ch = PyObject_GetAttrString(m, "chained");
                    if (!msref || !ch) { Py_XDECREF(msref); Py_XDECREF(ch); rc = -1; break; }
                    uint32_t msl = 0, msg = 0, act = 0, isrc = 0, msw = 0, mmaxo = 0, mfl = 0, toff = 0, tlen = 0, eoff = 0, elen = 0;
                    uint64_t mpos = 0, mprot = 0;
                    uint32_t ck = 0, psl = 0, psg = 0;
                    uint64_t ptick = 0;
                    if (get_u32_attr(msref, "slot", &msl) < 0 || get_u32_attr(msref, "generation", &msg) < 0 ||
                        get_u32_attr(m, "action", &act) < 0 || get_u32_attr(m, "input_source", &isrc) < 0 ||
                        get_u32_attr(m, "spec_width", &msw) < 0 || get_u32_attr(m, "max_output", &mmaxo) < 0 ||
                        get_u64_attr(m, "position", &mpos) < 0 || get_u64_attr(m, "protected_prefix_end", &mprot) < 0 ||
                        get_u32_attr(m, "flags", &mfl) < 0 || get_u32_attr(m, "tokens_offset", &toff) < 0 ||
                        get_u32_attr(m, "tokens_len", &tlen) < 0 || get_u32_attr(m, "ext_offset", &eoff) < 0 ||
                        get_u32_attr(m, "ext_len", &elen) < 0) {
                        Py_DECREF(msref); Py_DECREF(ch); rc = -1; break;
                    }
                    if (msw > UINT16_MAX || (uint64_t)toff + tlen > (uint64_t)tok_cnt ||
                        (eoff & 7U) || (uint64_t)eoff + elen > (uint64_t)sbuf.len ||
                        (elen && (eoff < s_ext_b || !ivs ||
                         validate_ext_buf((const uint8_t *)sbuf.buf + eoff, elen) < 0))) {
                        PyErr_SetString(PyExc_ValueError, "invalid StepMember fields");
                        Py_DECREF(msref); Py_DECREF(ch); rc = -1; break;
                    }
                    if (elen) ivs[n_ivs++] = (Interval){eoff, (size_t)eoff + elen};
                    if (ch != Py_None) {
                        PyObject *psref = PyObject_GetAttrString(ch, "producer_slot_ref");
                        if (!psref || get_u32_attr(psref, "slot", &psl) < 0 ||
                            get_u32_attr(psref, "generation", &psg) < 0 ||
                            get_u64_attr(ch, "producer_ticket", &ptick) < 0 ||
                            get_u32_attr(ch, "result_kind", &ck) < 0) {
                            Py_XDECREF(psref); Py_DECREF(msref); Py_DECREF(ch); rc = -1; break;
                        }
                        Py_DECREF(psref);
                    }
                    Py_DECREF(msref);
                    Py_DECREF(ch);
                    rc |= bb_u32(b, msl);
                    rc |= bb_u32(b, msg);
                    rc |= bb_u8(b, (uint8_t)act);
                    rc |= bb_u8(b, (uint8_t)isrc);
                    rc |= bb_u8(b, (uint8_t)ck);
                    rc |= bb_u8(b, 0);
                    rc |= bb_u16(b, (uint16_t)msw);
                    rc |= bb_u16(b, (uint16_t)mmaxo);
                    rc |= bb_u64(b, mpos);
                    rc |= bb_u64(b, mprot);
                    rc |= bb_u64(b, ptick);
                    rc |= bb_u32(b, psl);
                    rc |= bb_u32(b, psg);
                    rc |= bb_u32(b, mfl);
                    rc |= bb_u32(b, toff);
                    rc |= bb_u32(b, tlen);
                    rc |= bb_u32(b, eoff);
                    rc |= bb_u32(b, elen);
                    rc |= bb_u32(b, 0);
                }
                if (rc == 0 && ivs)
                    rc = validate_step_ext_ranges((size_t)sbuf.len, s_ext_b, ivs, n_ivs);
                free(ivs);
                size_t pushed = 0;
                if (rc == 0) rc = push_u32_pylist(b, toks, &pushed);
                if (rc == 0) rc = bb_pad8(b, pushed * 4U);
                if (rc == 0) rc = bb_push_bytes(b, sbuf.buf, (size_t)sbuf.len);
            }
            if (got_sbuf) PyBuffer_Release(&sbuf);
            Py_XDECREF(mf);
            Py_DECREF(shape); Py_DECREF(mems); Py_DECREF(toks); Py_DECREF(sext);
        }
    }

    if (rc == 0) rc = bb_push_bytes(b, ext_buf.buf, (size_t)ext_buf.len);
    PyBuffer_Release(&ext_buf);
    Py_DECREF(ops_fast);
    Py_DECREF(step);
    Py_DECREF(ext);
    return rc;
}

static PyObject *py_encode_step_submit(PyObject *self, PyObject *arg) {
    (void)self;
    ByteBuf b;
    if (bb_init(&b, 512) < 0) return NULL;
    if (encode_step_submit_into(&b, arg) < 0) {
        bb_free(&b);
        return NULL;
    }
    PyObject *out = PyBytes_FromStringAndSize((const char *)b.data, (Py_ssize_t)b.len);
    bb_free(&b);
    return out;
}

/* WriteReceipt key comparison for uniqueness/sortedness check */
typedef struct {
    uint32_t op_index;
    uint32_t slot;
    uint32_t gen;
    uint32_t target_index;
    uint16_t kind;
} WrKey;

static int wrkey_le(const WrKey *a, const WrKey *b) {
    if (a->op_index != b->op_index) return a->op_index < b->op_index;
    if (a->slot != b->slot) return a->slot < b->slot;
    if (a->gen != b->gen) return a->gen < b->gen;
    if (a->target_index != b->target_index) return a->target_index < b->target_index;
    return a->kind < b->kind;
}

/* Decode Tag 2: StepDone */
static PyObject *py_decode_step_done(PyObject *self, PyObject *arg) {
    (void)self;
    if (ensure_ready() < 0) return NULL;
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) return NULL;
    Cur cur = { (const uint8_t *)view.buf, (size_t)view.len, 0 };
    if (cur_need(&cur, 32) < 0) { PyBuffer_Release(&view); return NULL; }
    uint64_t ticket = rd_u64(cur.buf);
    uint32_t op_cnt = rd_u32(cur.buf + 8);
    uint32_t res_cnt = rd_u32(cur.buf + 12);
    uint32_t wr_cnt = rd_u32(cur.buf + 16);
    uint32_t ext_len = rd_u32(cur.buf + 20);
    uint32_t flags = rd_u32(cur.buf + 24);
    uint32_t r0 = rd_u32(cur.buf + 28);
    cur.pos = 32;
    if (r0 != 0 || ticket == 0) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "invalid StepDone header");
        return NULL;
    }

    PyObject *op_list = PyList_New((Py_ssize_t)op_cnt);
    uint32_t *seen_ops = op_cnt ? (uint32_t *)malloc((size_t)op_cnt * sizeof(uint32_t)) : NULL;
    uint32_t *failed_ops = op_cnt ? (uint32_t *)malloc((size_t)op_cnt * sizeof(uint32_t)) : NULL;
    uint32_t n_failed = 0;
    if (!op_list || (op_cnt && (!seen_ops || !failed_ops))) {
        free(seen_ops); free(failed_ops); Py_XDECREF(op_list); PyBuffer_Release(&view);
        return PyErr_NoMemory();
    }
    for (uint32_t i = 0; i < op_cnt; ++i) {
        if (cur_need(&cur, 24) < 0) {
            free(seen_ops); free(failed_ops); Py_DECREF(op_list); PyBuffer_Release(&view); return NULL;
        }
        const uint8_t *p = cur.buf + cur.pos;
        cur.pos += 24;
        uint32_t oidx = rd_u32(p);
        uint32_t sl = rd_u32(p + 4);
        uint32_t sg = rd_u32(p + 8);
        uint8_t st = p[12];
        uint32_t fcode = rd_u32(p + 16);
        uint32_t r1 = rd_u32(p + 20);
        if (p[13] != 0 || p[14] != 0 || p[15] != 0 || r1 != 0 || st > 2U || (st != 1U && fcode != 0)) {
            free(seen_ops); free(failed_ops); Py_DECREF(op_list); PyBuffer_Release(&view);
            PyErr_SetString(PyExc_ValueError, "invalid OpStatus");
            return NULL;
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (seen_ops[j] == oidx) {
                free(seen_ops); free(failed_ops); Py_DECREF(op_list); PyBuffer_Release(&view);
                PyErr_SetString(PyExc_ValueError, "duplicate op_index");
                return NULL;
            }
        }
        seen_ops[i] = oidx;
        if (st != 0U) failed_ops[n_failed++] = oidx;
        PyObject *sref = make_slot_ref(sl, sg);
        PyObject *st_obj = call_enum(G.OpStatusKind, st);
        PyObject *item = (sref && st_obj) ? PyObject_CallFunction(G.OpStatus, "INNI", oidx, sref, st_obj, fcode) : NULL;
        if (!item) {
            if (!sref) Py_XDECREF(st_obj);
            free(seen_ops); free(failed_ops); Py_DECREF(op_list); PyBuffer_Release(&view); return NULL;
        }
        PyList_SET_ITEM(op_list, (Py_ssize_t)i, item);
    }
    free(seen_ops);

    PyObject *wr_list = PyList_New((Py_ssize_t)wr_cnt);
    if (!wr_list) { free(failed_ops); Py_DECREF(op_list); PyBuffer_Release(&view); return NULL; }
    int has_prev = 0;
    WrKey prev = {0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < wr_cnt; ++i) {
        if (cur_need(&cur, 32) < 0) {
            free(failed_ops); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view); return NULL;
        }
        const uint8_t *p = cur.buf + cur.pos;
        cur.pos += 32;
        uint32_t oidx = rd_u32(p);
        uint32_t sl = rd_u32(p + 4);
        uint32_t sg = rd_u32(p + 8);
        uint32_t tidx = rd_u32(p + 12);
        uint16_t kind = rd_u16(p + 16);
        uint16_t wr0 = rd_u16(p + 18);
        uint32_t wr1 = rd_u32(p + 20);
        uint64_t wb = rd_u64(p + 24);
        if (wr0 != 0 || wr1 != 0 || wb == 0) {
            free(failed_ops); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
            PyErr_SetString(PyExc_ValueError, "invalid WriteReceipt");
            return NULL;
        }
        for (uint32_t j = 0; j < n_failed; ++j) {
            if (failed_ops[j] == oidx) {
                free(failed_ops); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
                PyErr_SetString(PyExc_ValueError, "WriteReceipt for failed op");
                return NULL;
            }
        }
        uint32_t pk = 0xFFFFFFFFU - oidx;
        if (pk <= 0xFFFFU && pk != (uint32_t)kind) {
            free(failed_ops); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
            PyErr_SetString(PyExc_ValueError, "page WriteReceipt kind mismatch");
            return NULL;
        }
        WrKey key = { oidx, sl, sg, tidx, kind };
        if (has_prev && !wrkey_le(&prev, &key)) {
            free(failed_ops); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
            PyErr_SetString(PyExc_ValueError, "unordered or duplicate WriteReceipt");
            return NULL;
        }
        prev = key;
        has_prev = 1;
        PyObject *sref = make_slot_ref(sl, sg);
        PyObject *wobj = sref ? PyObject_CallFunction(G.WriteReceipt, "INIHK",
            oidx, sref, tidx, (unsigned int)kind, (unsigned long long)wb) : NULL;
        if (!wobj) {
            free(failed_ops); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view); return NULL;
        }
        PyList_SET_ITEM(wr_list, (Py_ssize_t)i, wobj);
    }
    free(failed_ops);

    PyObject *res_list = PyList_New((Py_ssize_t)res_cnt);
    uint64_t *seen_res = res_cnt ? (uint64_t *)malloc((size_t)res_cnt * sizeof(uint64_t)) : NULL;
    if (!res_list || (res_cnt && !seen_res)) {
        free(seen_res); Py_XDECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
        return PyErr_NoMemory();
    }
    for (uint32_t i = 0; i < res_cnt; ++i) {
        if (cur_need(&cur, 40) < 0) {
            free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view); return NULL;
        }
        const uint8_t *p = cur.buf + cur.pos;
        cur.pos += 40;
        uint32_t sl = rd_u32(p);
        uint32_t sg = rd_u32(p + 4);
        uint64_t cpos = rd_u64(p + 8);
        uint16_t accp = rd_u16(p + 16);
        uint8_t fr_w = p[18];
        uint8_t mst_w = p[19];
        uint32_t fcode = rd_u32(p + 20);
        uint32_t tcnt = rd_u32(p + 24);
        uint32_t scnt = rd_u32(p + 28);
        uint32_t rext_len = rd_u32(p + 32);
        uint32_t mr0 = rd_u32(p + 36);
        if (mr0 != 0 || fr_w > 4U || mst_w > 2U || (mst_w != 1U && fcode != 0) || (scnt != 0 && scnt != tcnt)) {
            free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
            PyErr_SetString(PyExc_ValueError, "invalid StepMemberResult header");
            return NULL;
        }
        uint64_t skey = ((uint64_t)sl << 32) | sg;
        for (uint32_t j = 0; j < i; ++j) {
            if (seen_res[j] == skey) {
                free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
                PyErr_SetString(PyExc_ValueError, "duplicate slot_ref in StepDone");
                return NULL;
            }
        }
        seen_res[i] = skey;
        PyObject *toks = cur_u32_list(&cur, tcnt);
        if (!toks || cur_pad8(&cur, (size_t)tcnt * 4U) < 0) {
            Py_XDECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
            return NULL;
        }
        PyObject *scores = PyList_New((Py_ssize_t)scnt);
        if (!scores) {
            Py_DECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
            return NULL;
        }
        for (uint32_t s = 0; s < scnt; ++s) {
            if (cur_need(&cur, 8) < 0) {
                Py_DECREF(scores); Py_DECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
                return NULL;
            }
            float clp = rd_f32(cur.buf + cur.pos);
            uint16_t tc = rd_u16(cur.buf + cur.pos + 4);
            uint16_t sr0 = rd_u16(cur.buf + cur.pos + 6);
            cur.pos += 8;
            if (sr0 != 0 || !isfinite(clp)) {
                Py_DECREF(scores); Py_DECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
                PyErr_SetString(PyExc_ValueError, "invalid ScoreEntry");
                return NULL;
            }
            PyObject *tops = PyList_New((Py_ssize_t)tc);
            if (!tops) {
                Py_DECREF(scores); Py_DECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
                return NULL;
            }
            for (uint16_t q = 0; q < tc; ++q) {
                if (cur_need(&cur, 8) < 0) {
                    Py_DECREF(tops); Py_DECREF(scores); Py_DECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
                    return NULL;
                }
                uint32_t ttid = rd_u32(cur.buf + cur.pos);
                float tlp = rd_f32(cur.buf + cur.pos + 4);
                cur.pos += 8;
                if (!isfinite(tlp)) {
                    Py_DECREF(tops); Py_DECREF(scores); Py_DECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
                    PyErr_SetString(PyExc_ValueError, "non-finite top score");
                    return NULL;
                }
                PyObject *pair = Py_BuildValue("(Id)", ttid, (double)tlp);
                if (!pair) {
                    Py_DECREF(tops); Py_DECREF(scores); Py_DECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
                    return NULL;
                }
                PyList_SET_ITEM(tops, (Py_ssize_t)q, pair);
            }
            PyObject *se = PyObject_CallFunction(G.ScoreEntry, "dN", (double)clp, tops);
            if (!se) {
                Py_DECREF(scores); Py_DECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
                return NULL;
            }
            PyList_SET_ITEM(scores, (Py_ssize_t)s, se);
        }
        if (cur_need(&cur, rext_len) < 0 || validate_ext_buf(cur.buf + cur.pos, rext_len) < 0) {
            Py_DECREF(scores); Py_DECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
            return NULL;
        }
        PyObject *rext = PyBytes_FromStringAndSize((const char *)(cur.buf + cur.pos), (Py_ssize_t)rext_len);
        cur.pos += rext_len;
        PyObject *sref = make_slot_ref(sl, sg);
        PyObject *fr_obj = (fr_w == 0) ? Py_NewRef(Py_None) : call_enum(G.FinishReason, fr_w);
        PyObject *mst_obj = call_enum(G.MemberStatus, mst_w);
        if (!rext || !sref || !fr_obj || !mst_obj) {
            Py_XDECREF(rext); Py_XDECREF(sref); Py_XDECREF(fr_obj); Py_XDECREF(mst_obj);
            Py_DECREF(scores); Py_DECREF(toks); free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
            return NULL;
        }
        PyObject *robj = PyObject_CallFunction(G.StepMemberResult, "NKHNNINNN",
            sref, (unsigned long long)cpos, (unsigned int)accp, fr_obj, mst_obj, fcode, toks, scores, rext);
        if (!robj) {
            free(seen_res); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view);
            return NULL;
        }
        PyList_SET_ITEM(res_list, (Py_ssize_t)i, robj);
    }
    free(seen_res);

    if (cur_need(&cur, ext_len) < 0 || validate_ext_buf(cur.buf + cur.pos, ext_len) < 0) {
        Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view); return NULL;
    }
    PyObject *dext = PyBytes_FromStringAndSize((const char *)(cur.buf + cur.pos), (Py_ssize_t)ext_len);
    cur.pos += ext_len;
    if (!dext || cur_finish_padded(&cur) < 0) {
        Py_XDECREF(dext); Py_DECREF(res_list); Py_DECREF(wr_list); Py_DECREF(op_list); PyBuffer_Release(&view); return NULL;
    }
    PyBuffer_Release(&view);
    return PyObject_CallFunction(G.StepDone, "KINNNN",
        (unsigned long long)ticket, flags, op_list, wr_list, res_list, dext);
}

/* Encode Tag 2: StepDone */
static int encode_step_done_into(ByteBuf *b, PyObject *done) {
    if (ensure_ready() < 0) return -1;
    uint64_t ticket = 0;
    uint32_t flags = 0;
    if (get_u64_attr(done, "ticket", &ticket) < 0 || get_u32_attr(done, "flags", &flags) < 0 || ticket == 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid StepDone");
        return -1;
    }
    PyObject *ops_o = PyObject_GetAttrString(done, "op_statuses");
    PyObject *wr_o = PyObject_GetAttrString(done, "writes");
    PyObject *res_o = PyObject_GetAttrString(done, "results");
    PyObject *ext_o = PyObject_GetAttrString(done, "ext");
    if (!ops_o || !wr_o || !res_o || !ext_o) {
        Py_XDECREF(ops_o); Py_XDECREF(wr_o); Py_XDECREF(res_o); Py_XDECREF(ext_o); return -1;
    }
    PyObject *of = PySequence_Fast(ops_o, "op_statuses");
    PyObject *wf = PySequence_Fast(wr_o, "writes");
    PyObject *rf = PySequence_Fast(res_o, "results");
    Py_DECREF(ops_o); Py_DECREF(wr_o); Py_DECREF(res_o);
    Py_buffer ebuf;
    if (!of || !wf || !rf || PyObject_GetBuffer(ext_o, &ebuf, PyBUF_SIMPLE) < 0) {
        Py_XDECREF(of); Py_XDECREF(wf); Py_XDECREF(rf); Py_DECREF(ext_o); return -1;
    }
    if (validate_ext_buf((const uint8_t *)ebuf.buf, (size_t)ebuf.len) < 0) {
        PyBuffer_Release(&ebuf); Py_DECREF(of); Py_DECREF(wf); Py_DECREF(rf); Py_DECREF(ext_o); return -1;
    }
    Py_ssize_t op_cnt = PySequence_Fast_GET_SIZE(of);
    Py_ssize_t wr_cnt = PySequence_Fast_GET_SIZE(wf);
    Py_ssize_t res_cnt = PySequence_Fast_GET_SIZE(rf);

    int rc = 0;
    rc |= bb_u64(b, ticket);
    rc |= bb_u32(b, (uint32_t)op_cnt);
    rc |= bb_u32(b, (uint32_t)res_cnt);
    rc |= bb_u32(b, (uint32_t)wr_cnt);
    rc |= bb_u32(b, (uint32_t)ebuf.len);
    rc |= bb_u32(b, flags);
    rc |= bb_u32(b, 0);

    for (Py_ssize_t i = 0; i < op_cnt && rc == 0; ++i) {
        PyObject *st = PySequence_Fast_GET_ITEM(of, i);
        PyObject *sref = PyObject_GetAttrString(st, "slot_ref");
        uint32_t oidx = 0, sl = 0, sg = 0, stv = 0, fcode = 0;
        if (!sref || get_u32_attr(st, "op_index", &oidx) < 0 ||
            get_u32_attr(sref, "slot", &sl) < 0 || get_u32_attr(sref, "generation", &sg) < 0 ||
            get_u32_attr(st, "status", &stv) < 0 || get_u32_attr(st, "fault_code", &fcode) < 0) {
            Py_XDECREF(sref); rc = -1; break;
        }
        Py_DECREF(sref);
        rc |= bb_u32(b, oidx);
        rc |= bb_u32(b, sl);
        rc |= bb_u32(b, sg);
        rc |= bb_u8(b, (uint8_t)stv);
        rc |= bb_push_zeros(b, 3);
        rc |= bb_u32(b, fcode);
        rc |= bb_u32(b, 0);
    }

    for (Py_ssize_t i = 0; i < wr_cnt && rc == 0; ++i) {
        PyObject *w = PySequence_Fast_GET_ITEM(wf, i);
        PyObject *sref = PyObject_GetAttrString(w, "slot_ref");
        uint32_t oidx = 0, sl = 0, sg = 0, tidx = 0, kind = 0;
        uint64_t wb = 0;
        if (!sref || get_u32_attr(w, "op_index", &oidx) < 0 ||
            get_u32_attr(sref, "slot", &sl) < 0 || get_u32_attr(sref, "generation", &sg) < 0 ||
            get_u32_attr(w, "target_index", &tidx) < 0 || get_u32_attr(w, "kind", &kind) < 0 ||
            get_u64_attr(w, "written_bytes", &wb) < 0 || wb == 0) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid WriteReceipt");
            Py_XDECREF(sref); rc = -1; break;
        }
        Py_DECREF(sref);
        rc |= bb_u32(b, oidx);
        rc |= bb_u32(b, sl);
        rc |= bb_u32(b, sg);
        rc |= bb_u32(b, tidx);
        rc |= bb_u16(b, (uint16_t)kind);
        rc |= bb_u16(b, 0);
        rc |= bb_u32(b, 0);
        rc |= bb_u64(b, wb);
    }

    for (Py_ssize_t i = 0; i < res_cnt && rc == 0; ++i) {
        PyObject *r = PySequence_Fast_GET_ITEM(rf, i);
        PyObject *sref = PyObject_GetAttr(r, G.slot_ref);
        PyObject *fr = PyObject_GetAttr(r, G.finish_reason);
        PyObject *toks = PyObject_GetAttr(r, G.tokens);
        PyObject *scores = PyObject_GetAttr(r, G.scores);
        PyObject *rext = PyObject_GetAttr(r, G.ext);
        if (!sref || !fr || !toks || !scores || !rext) {
            Py_XDECREF(sref); Py_XDECREF(fr); Py_XDECREF(toks); Py_XDECREF(scores); Py_XDECREF(rext);
            rc = -1; break;
        }
        uint32_t sl = 0, sg = 0, accp = 0, mst = 0, fcode = 0;
        uint64_t cpos = 0;
        uint8_t fr_w = 0;
        if (fr != Py_None) {
            fr_w = (uint8_t)PyLong_AsUnsignedLong(fr);
            if (PyErr_Occurred()) rc = -1;
        }
        PyObject *sf = (rc == 0) ? PySequence_Fast(scores, "scores") : NULL;
        Py_ssize_t tcnt = (rc == 0) ? PySequence_Length(toks) : -1;
        Py_buffer rbuf;
        int got_rbuf = 0;
        if (rc == 0) {
            if (!sf || tcnt < 0 || PyObject_GetBuffer(rext, &rbuf, PyBUF_SIMPLE) < 0) rc = -1;
            else {
                got_rbuf = 1;
                if (validate_ext_buf((const uint8_t *)rbuf.buf, (size_t)rbuf.len) < 0) rc = -1;
            }
        }
        if (rc == 0 && (
            get_u32_attr(sref, "slot", &sl) < 0 || get_u32_attr(sref, "generation", &sg) < 0 ||
            get_u64_attr(r, "committed_pos", &cpos) < 0 || get_u32_attr(r, "accepted_proposals", &accp) < 0 ||
            get_u32_attr(r, "status", &mst) < 0 || get_u32_attr(r, "fault_code", &fcode) < 0)) {
            rc = -1;
        }
        if (rc == 0 && PySequence_Fast_GET_SIZE(sf) != 0 && PySequence_Fast_GET_SIZE(sf) != tcnt) {
            PyErr_SetString(PyExc_ValueError, "StepMemberResult score_count mismatch");
            rc = -1;
        }
        if (rc == 0) {
            Py_ssize_t scnt = PySequence_Fast_GET_SIZE(sf);
            rc |= bb_u32(b, sl);
            rc |= bb_u32(b, sg);
            rc |= bb_u64(b, cpos);
            rc |= bb_u16(b, (uint16_t)accp);
            rc |= bb_u8(b, fr_w);
            rc |= bb_u8(b, (uint8_t)mst);
            rc |= bb_u32(b, fcode);
            rc |= bb_u32(b, (uint32_t)tcnt);
            rc |= bb_u32(b, (uint32_t)scnt);
            rc |= bb_u32(b, (uint32_t)rbuf.len);
            rc |= bb_u32(b, 0);
            size_t pushed = 0;
            if (rc == 0) rc = push_u32_pylist(b, toks, &pushed);
            if (rc == 0) rc = bb_pad8(b, pushed * 4U);
            for (Py_ssize_t s = 0; s < scnt && rc == 0; ++s) {
                PyObject *se = PySequence_Fast_GET_ITEM(sf, s);
                float clp = 0.0f;
                PyObject *tops = PyObject_GetAttr(se, G.top_scores);
                PyObject *tf = tops ? PySequence_Fast(tops, "top_scores") : NULL;
                Py_XDECREF(tops);
                if (!tf || get_f32_attr(se, "chosen_logprob", &clp) < 0) {
                    Py_XDECREF(tf); rc = -1; break;
                }
                Py_ssize_t tc = PySequence_Fast_GET_SIZE(tf);
                rc |= bb_f32(b, clp);
                rc |= bb_u16(b, (uint16_t)tc);
                rc |= bb_u16(b, 0);
                for (Py_ssize_t q = 0; q < tc && rc == 0; ++q) {
                    PyObject *pair = PySequence_Fast_GET_ITEM(tf, q);
                    PyObject *pf = PySequence_Fast(pair, "score pair");
                    if (!pf || PySequence_Fast_GET_SIZE(pf) != 2) {
                        Py_XDECREF(pf); PyErr_SetString(PyExc_ValueError, "score pair"); rc = -1; break;
                    }
                    uint32_t tid = (uint32_t)PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(pf, 0));
                    double lp = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(pf, 1));
                    Py_DECREF(pf);
                    if (PyErr_Occurred() || !isfinite(lp)) {
                        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "non-finite top score");
                        rc = -1; break;
                    }
                    rc |= bb_u32(b, tid);
                    rc |= bb_f32(b, (float)lp);
                }
                Py_DECREF(tf);
            }
            if (rc == 0) rc = bb_push_bytes(b, rbuf.buf, (size_t)rbuf.len);
        }
        if (got_rbuf) PyBuffer_Release(&rbuf);
        Py_XDECREF(sf);
        Py_DECREF(sref); Py_DECREF(fr); Py_DECREF(toks); Py_DECREF(scores); Py_DECREF(rext);
    }

    if (rc == 0) rc = bb_push_bytes(b, ebuf.buf, (size_t)ebuf.len);
    PyBuffer_Release(&ebuf);
    Py_DECREF(of); Py_DECREF(wf); Py_DECREF(rf); Py_DECREF(ext_o);
    return rc;
}

static PyObject *py_encode_step_done(PyObject *self, PyObject *arg) {
    (void)self;
    ByteBuf b;
    if (bb_init(&b, 256) < 0) return NULL;
    if (encode_step_done_into(&b, arg) < 0) {
        bb_free(&b);
        return NULL;
    }
    PyObject *out = PyBytes_FromStringAndSize((const char *)b.data, (Py_ssize_t)b.len);
    bb_free(&b);
    return out;
}

static PyObject *py_ring_try_push_step_done(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long long ctl_addr, ring_addr, cap, tail, seen_head, pub_tail;
    unsigned int flags;
    PyObject *done_obj;
    int do_flush;
    if (!PyArg_ParseTuple(
            args, "KKKKKKIOp",
            &ctl_addr, &ring_addr, &cap, &tail, &seen_head, &pub_tail,
            &flags, &done_obj, &do_flush)) {
        return NULL;
    }
    ByteBuf b;
    if (bb_init(&b, 256) < 0) return NULL;
    if (encode_step_done_into(&b, done_obj) < 0) {
        bb_free(&b);
        return NULL;
    }
    PyObject *bytes_obj = PyBytes_FromStringAndSize((const char *)b.data, (Py_ssize_t)b.len);
    bb_free(&b);
    if (!bytes_obj) return NULL;
    PyObject *call_args = Py_BuildValue("(KKKKKKIIOO)",
        ctl_addr, ring_addr, cap, tail, seen_head, pub_tail,
        (unsigned int)TAG_STEP_DONE, flags, bytes_obj, do_flush ? Py_True : Py_False);
    Py_DECREF(bytes_obj);
    if (!call_args) return NULL;
    PyObject *res = py_ring_try_push(NULL, call_args);
    Py_DECREF(call_args);
    return res;
}

/* Fast hot-path fixed-size messages: RequestCancel, Credit, AuxCancel, Pressure */
static PyObject *py_encode_request_cancel(PyObject *self, PyObject *arg) {
    (void)self;
    uint64_t sid = 0; uint32_t reason = 0;
    if (get_u64_attr(arg, "stream_id", &sid) < 0 || get_u32_attr(arg, "reason", &reason) < 0 || sid == 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid RequestCancel");
        return NULL;
    }
    uint8_t out[16];
    wr_u64(out, sid); wr_u32(out + 8, reason); wr_u32(out + 12, 0);
    return PyBytes_FromStringAndSize((const char *)out, 16);
}

static PyObject *py_decode_request_cancel(PyObject *self, PyObject *arg) {
    (void)self;
    if (ensure_ready() < 0) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(arg, &v, PyBUF_SIMPLE) < 0) return NULL;
    Cur cur = { (const uint8_t *)v.buf, (size_t)v.len, 0 };
    if (cur_need(&cur, 16) < 0) { PyBuffer_Release(&v); return NULL; }
    uint64_t sid = rd_u64(cur.buf);
    uint32_t reason = rd_u32(cur.buf + 8);
    uint32_t r0 = rd_u32(cur.buf + 12);
    cur.pos = 16;
    int ok = (sid != 0 && r0 == 0 && cur_finish_padded(&cur) == 0);
    PyBuffer_Release(&v);
    if (!ok) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid RequestCancel"); return NULL; }
    PyObject *r_obj = call_enum(G.CancelReason, reason);
    if (!r_obj) return NULL;
    return PyObject_CallFunction(G.RequestCancel, "KN", (unsigned long long)sid, r_obj);
}

static PyObject *py_encode_credit(PyObject *self, PyObject *arg) {
    (void)self;
    uint64_t sid = 0, ct = 0, cb = 0;
    if (get_u64_attr(arg, "stream_id", &sid) < 0 || get_u64_attr(arg, "cumulative_tokens", &ct) < 0 ||
        get_u64_attr(arg, "cumulative_bytes", &cb) < 0 || sid == 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid Credit");
        return NULL;
    }
    uint8_t out[24];
    wr_u64(out, sid); wr_u64(out + 8, ct); wr_u64(out + 16, cb);
    return PyBytes_FromStringAndSize((const char *)out, 24);
}

static PyObject *py_decode_credit(PyObject *self, PyObject *arg) {
    (void)self;
    if (ensure_ready() < 0) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(arg, &v, PyBUF_SIMPLE) < 0) return NULL;
    Cur cur = { (const uint8_t *)v.buf, (size_t)v.len, 0 };
    if (cur_need(&cur, 24) < 0) { PyBuffer_Release(&v); return NULL; }
    uint64_t sid = rd_u64(cur.buf);
    uint64_t ct = rd_u64(cur.buf + 8);
    uint64_t cb = rd_u64(cur.buf + 16);
    cur.pos = 24;
    int ok = (sid != 0 && cur_finish_padded(&cur) == 0);
    PyBuffer_Release(&v);
    if (!ok) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid Credit"); return NULL; }
    return PyObject_CallFunction(G.Credit, "KKK", (unsigned long long)sid, (unsigned long long)ct, (unsigned long long)cb);
}

static PyObject *py_encode_aux_done(PyObject *self, PyObject *arg) {
    (void)self;
    uint64_t ticket;
    uint32_t released;
    if (get_u64_attr(arg, "ticket", &ticket) < 0 ||
        get_u32_attr(arg, "readers_released", &released) < 0) return NULL;
    PyObject *items = PyObject_GetAttrString(arg, "items");
    PyObject *ext = PyObject_GetAttrString(arg, "ext");
    PyObject *out = NULL;
    if (!items || !ext) goto done;
    Py_ssize_t count = PySequence_Size(items);
    if (count < 0) goto done;
    if (!ticket || released > 1 || count > UINT32_MAX || !PyBytes_Check(ext) ||
        PyBytes_GET_SIZE(ext) > UINT32_MAX) goto invalid;
    size_t len = (size_t)PyBytes_GET_SIZE(ext);
    const char *data = PyBytes_AS_STRING(ext);
    if (validate_ext_buf((const uint8_t *)data, len) < 0) goto done;
    out = PyBytes_FromStringAndSize(NULL, 24 + count * 40 + len);
    if (!out) goto done;
    uint8_t *p = (uint8_t *)PyBytes_AS_STRING(out);
    wr_u64(p, ticket);
    wr_u32(p + 8, (uint32_t)count);
    wr_u32(p + 12, released);
    wr_u32(p + 16, (uint32_t)len);
    wr_u32(p + 20, 0);
    p += 24;
    for (Py_ssize_t k = 0; k < count; ++k, p += 40) {
        PyObject *item = PySequence_GetItem(items, k);
        if (!item) goto invalid;
        PyObject *id = PyObject_GetAttrString(item, "artifact_id");
        uint32_t status, flags, fault;
        uint64_t offset, bytes;
        int ok = id && PyBytes_Check(id) && PyBytes_GET_SIZE(id) == 16 &&
            get_u32_attr(item, "status", &status) == 0 && status <= 3 &&
            get_u32_attr(item, "flags", &flags) == 0 && flags <= UINT8_MAX &&
            get_u32_attr(item, "fault_code", &fault) == 0 &&
            get_u64_attr(item, "valid_offset", &offset) == 0 &&
            get_u64_attr(item, "valid_bytes", &bytes) == 0 && bytes <= UINT64_MAX - offset;
        if (ok) {
            memcpy(p, PyBytes_AS_STRING(id), 16);
            p[16] = (uint8_t)status;
            p[17] = (uint8_t)flags;
            wr_u16(p + 18, 0);
            wr_u32(p + 20, fault);
            wr_u64(p + 24, offset);
            wr_u64(p + 32, bytes);
        }
        Py_XDECREF(id);
        Py_DECREF(item);
        if (!ok) goto invalid;
    }
    memcpy(p, data, len);
    goto done;
invalid:
    Py_CLEAR(out);
    PyErr_SetString(PyExc_ValueError, "invalid AuxDone");
done:
    Py_XDECREF(items);
    Py_XDECREF(ext);
    return out;
}

static PyObject *py_decode_aux_done(PyObject *self, PyObject *arg) {
    (void)self;
    Py_buffer view;
    if (ensure_ready() < 0 || PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) return NULL;
    Cur cur = { (const uint8_t *)view.buf, (size_t)view.len, 0 };
    PyObject *items = NULL, *out = NULL;
    if (cur_need(&cur, 24) < 0) goto done;
    uint64_t ticket = rd_u64(cur.buf);
    uint32_t count = rd_u32(cur.buf + 8), released = rd_u32(cur.buf + 12);
    uint32_t len = rd_u32(cur.buf + 16);
    cur.pos = 24;
    if (!ticket || released > 1 || rd_u32(cur.buf + 20) ||
        cur_need(&cur, (size_t)count * 40 + len) < 0) goto invalid;
    items = PyList_New(count);
    if (!items) goto done;
    for (uint32_t k = 0; k < count; ++k, cur.pos += 40) {
        const uint8_t *p = cur.buf + cur.pos;
        uint64_t offset = rd_u64(p + 24), bytes = rd_u64(p + 32);
        if (rd_u16(p + 18) || bytes > UINT64_MAX - offset) goto invalid;
        PyObject *status = call_enum(G.AuxItemStatus, p[16]);
        if (!status) goto done;
        PyObject *item = PyObject_CallFunction(G.AuxItemResult, "y#NIKKI",
            (const char *)p, (Py_ssize_t)16, status, rd_u32(p + 20),
            (unsigned long long)offset, (unsigned long long)bytes, (unsigned int)p[17]);
        if (!item) goto done;
        PyList_SET_ITEM(items, k, item);
    }
    const uint8_t *ext = cur.buf + cur.pos;
    cur.pos += len;
    if (validate_ext_buf(ext, len) < 0 || cur_finish_padded(&cur) < 0) goto done;
    out = PyObject_CallFunction(G.AuxDone, "KOOy#", (unsigned long long)ticket,
        released ? Py_True : Py_False, items, (const char *)ext, (Py_ssize_t)len);
    goto done;
invalid:
    PyErr_SetString(PyExc_ValueError, "invalid AuxDone");
done:
    Py_XDECREF(items);
    PyBuffer_Release(&view);
    return out;
}

static PyObject *py_encode_aux_cancel(PyObject *self, PyObject *arg) {
    (void)self;
    uint64_t tick = 0; uint32_t reason = 0;
    if (get_u64_attr(arg, "ticket", &tick) < 0 || get_u32_attr(arg, "reason", &reason) < 0 || tick == 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid AuxCancel");
        return NULL;
    }
    uint8_t out[16];
    wr_u64(out, tick); wr_u32(out + 8, reason); wr_u32(out + 12, 0);
    return PyBytes_FromStringAndSize((const char *)out, 16);
}

static PyObject *py_decode_aux_cancel(PyObject *self, PyObject *arg) {
    (void)self;
    if (ensure_ready() < 0) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(arg, &v, PyBUF_SIMPLE) < 0) return NULL;
    Cur cur = { (const uint8_t *)v.buf, (size_t)v.len, 0 };
    if (cur_need(&cur, 16) < 0) { PyBuffer_Release(&v); return NULL; }
    uint64_t tick = rd_u64(cur.buf);
    uint32_t reason = rd_u32(cur.buf + 8);
    uint32_t r0 = rd_u32(cur.buf + 12);
    cur.pos = 16;
    int ok = (tick != 0 && r0 == 0 && cur_finish_padded(&cur) == 0);
    PyBuffer_Release(&v);
    if (!ok) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid AuxCancel"); return NULL; }
    PyObject *r_obj = call_enum(G.CancelReason, reason);
    if (!r_obj) return NULL;
    return PyObject_CallFunction(G.AuxCancel, "KN", (unsigned long long)tick, r_obj);
}

static PyObject *py_encode_pressure(PyObject *self, PyObject *arg) {
    (void)self;
    uint64_t inc = 0, seq = 0, qtok = 0, atok = 0;
    uint32_t iv = 0, areq = 0, qreq = 0, tst = 0;
    if (get_u64_attr(arg, "incarnation", &inc) < 0 || get_u64_attr(arg, "sequence", &seq) < 0 ||
        get_u32_attr(arg, "interval_ms", &iv) < 0 || get_u32_attr(arg, "active_requests", &areq) < 0 ||
        get_u32_attr(arg, "queued_requests", &qreq) < 0 || get_u32_attr(arg, "throttle_state", &tst) < 0 ||
        get_u64_attr(arg, "queued_tokens", &qtok) < 0 || get_u64_attr(arg, "active_tokens", &atok) < 0) {
        return NULL;
    }
    PyObject *fb_o = PyObject_GetAttrString(arg, "free_blocks");
    PyObject *fby_o = PyObject_GetAttrString(arg, "free_bytes");
    PyObject *ext_o = PyObject_GetAttrString(arg, "ext");
    if (!fb_o || !fby_o || !ext_o) { Py_XDECREF(fb_o); Py_XDECREF(fby_o); Py_XDECREF(ext_o); return NULL; }
    uint8_t flags = 0;
    uint64_t fb = UNKNOWN_U64, fby = UNKNOWN_U64;
    if (fb_o != Py_None) { flags |= PRESSURE_HAS_BLOCKS; fb = PyLong_AsUnsignedLongLong(fb_o); }
    if (fby_o != Py_None) { flags |= PRESSURE_HAS_BYTES; fby = PyLong_AsUnsignedLongLong(fby_o); }
    Py_DECREF(fb_o); Py_DECREF(fby_o);
    if (PyErr_Occurred()) { Py_DECREF(ext_o); return NULL; }
    Py_buffer ebuf;
    if (PyObject_GetBuffer(ext_o, &ebuf, PyBUF_SIMPLE) < 0) { Py_DECREF(ext_o); return NULL; }
    if (validate_ext_buf((const uint8_t *)ebuf.buf, (size_t)ebuf.len) < 0) {
        PyBuffer_Release(&ebuf); Py_DECREF(ext_o); return NULL;
    }
    ByteBuf b;
    if (bb_init(&b, 72 + (size_t)ebuf.len) < 0) { PyBuffer_Release(&ebuf); Py_DECREF(ext_o); return NULL; }
    int rc = 0;
    rc |= bb_u64(&b, inc); rc |= bb_u64(&b, seq);
    rc |= bb_u32(&b, iv); rc |= bb_u32(&b, areq); rc |= bb_u32(&b, qreq);
    rc |= bb_u8(&b, (uint8_t)tst); rc |= bb_u8(&b, flags); rc |= bb_u16(&b, 0);
    rc |= bb_u64(&b, qtok); rc |= bb_u64(&b, atok);
    rc |= bb_u64(&b, fb); rc |= bb_u64(&b, fby);
    rc |= bb_u32(&b, (uint32_t)ebuf.len); rc |= bb_u32(&b, 0);
    rc |= bb_push_bytes(&b, ebuf.buf, (size_t)ebuf.len);
    PyBuffer_Release(&ebuf); Py_DECREF(ext_o);
    if (rc != 0) { bb_free(&b); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize((const char *)b.data, (Py_ssize_t)b.len);
    bb_free(&b);
    return out;
}

static PyObject *py_decode_pressure(PyObject *self, PyObject *arg) {
    (void)self;
    if (ensure_ready() < 0) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(arg, &v, PyBUF_SIMPLE) < 0) return NULL;
    Cur cur = { (const uint8_t *)v.buf, (size_t)v.len, 0 };
    if (cur_need(&cur, 72) < 0) { PyBuffer_Release(&v); return NULL; }
    const uint8_t *p = cur.buf;
    uint64_t inc = rd_u64(p);
    uint64_t seq = rd_u64(p + 8);
    uint32_t iv = rd_u32(p + 16);
    uint32_t areq = rd_u32(p + 20);
    uint32_t qreq = rd_u32(p + 24);
    uint8_t tst = p[28];
    uint8_t flags = p[29];
    uint16_t r0 = rd_u16(p + 30);
    uint64_t qtok = rd_u64(p + 32);
    uint64_t atok = rd_u64(p + 40);
    uint64_t fb_raw = rd_u64(p + 48);
    uint64_t fby_raw = rd_u64(p + 56);
    uint32_t elen = rd_u32(p + 64);
    uint32_t r1 = rd_u32(p + 68);
    cur.pos = 72;
    if (r0 != 0 || r1 != 0 || (flags & ~3U) != 0 || cur_need(&cur, elen) < 0 ||
        validate_ext_buf(cur.buf + cur.pos, elen) < 0) {
        PyBuffer_Release(&v);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid Pressure header");
        return NULL;
    }
    PyObject *ext = PyBytes_FromStringAndSize((const char *)(cur.buf + cur.pos), (Py_ssize_t)elen);
    cur.pos += elen;
    if (!ext || cur_finish_padded(&cur) < 0) { Py_XDECREF(ext); PyBuffer_Release(&v); return NULL; }
    PyBuffer_Release(&v);

    PyObject *fb_o;
    if (flags & PRESSURE_HAS_BLOCKS) {
        fb_o = PyLong_FromUnsignedLongLong(fb_raw);
    } else {
        if (fb_raw != UNKNOWN_U64) { Py_DECREF(ext); PyErr_SetString(PyExc_ValueError, "invalid absent free_blocks"); return NULL; }
        fb_o = Py_NewRef(Py_None);
    }
    PyObject *fby_o;
    if (flags & PRESSURE_HAS_BYTES) {
        fby_o = PyLong_FromUnsignedLongLong(fby_raw);
    } else {
        if (fby_raw != UNKNOWN_U64) { Py_XDECREF(fb_o); Py_DECREF(ext); PyErr_SetString(PyExc_ValueError, "invalid absent free_bytes"); return NULL; }
        fby_o = Py_NewRef(Py_None);
    }
    PyObject *tst_obj = call_enum(G.ThrottleState, tst);
    if (!fb_o || !fby_o || !tst_obj) { Py_XDECREF(fb_o); Py_XDECREF(fby_o); Py_XDECREF(tst_obj); Py_DECREF(ext); return NULL; }
    return PyObject_CallFunction(G.PressureSample, "KKIIINKKNNN",
        (unsigned long long)inc, (unsigned long long)seq, iv, areq, qreq, tst_obj,
        (unsigned long long)qtok, (unsigned long long)atok, fb_o, fby_o, ext);
}

static PyMethodDef FastIpcMethods[] = {
    {"ring_try_push",            py_ring_try_push,            METH_VARARGS, "Fast SHM ring push + optional flush."},
    {"ring_try_push_step_done",  py_ring_try_push_step_done,  METH_VARARGS, "Zero-copy StepDone encode directly into SHM ring."},
    {"ring_flush",               py_ring_flush,               METH_VARARGS, "Fast SHM ring flush."},
    {"ring_has_data",            py_ring_has_data,            METH_VARARGS, "Non-consuming check for available SHM ring data."},
    {"ring_try_pop",             py_ring_try_pop,             METH_VARARGS, "Fast SHM ring pop."},
    {"ring_try_pop_spin",        py_ring_try_pop_spin,        METH_VARARGS, "Single-call fast SHM ring pop with spin + arm_wait."},
    {"ring_try_pop_many",        py_ring_try_pop_many,        METH_VARARGS, "Non-blocking batch SHM ring pop up to max_items."},
    {"ring_arm_data_wait",       py_ring_arm_data_wait,       METH_VARARGS, "Dekker-safe arm DATA_WAIT=1 and re-check TAIL."},
    {"spin_wait_ne_u64",         py_spin_wait_ne_u64,         METH_VARARGS, "GIL-releasing CPU pause spin wait."},
    {"tp_shm_publish_req",       py_tp_shm_publish_req,       METH_VARARGS, "Publish SWMR TP SHM broadcast request."},
    {"tp_shm_wait_req",          py_tp_shm_wait_req,          METH_VARARGS, "Wait for next SWMR TP SHM broadcast request."},
    {"tp_shm_decode_req",        py_tp_shm_decode_req,        METH_VARARGS, "Zero-copy StepSubmit decode from SWMR SHM buffer."},
    {"tp_shm_publish_done",      py_tp_shm_publish_done,      METH_VARARGS, "Publish SWMR TP SHM per-rank completion status."},
    {"tp_shm_wait_all_done",     py_tp_shm_wait_all_done,     METH_VARARGS, "Wait for all TP ranks to complete a sequence."},
    {"tp_shm_try_wait_all_done", py_tp_shm_try_wait_all_done, METH_VARARGS, "Non-blocking poll for TP rank completion or immediate error."},
    {"init_contract_types",      py_init_contract_types,      METH_VARARGS, "Register contract Python dataclasses for C codec."},
    {"iter_ext_records",         py_iter_ext_records,         METH_O,       "Strict 8-byte aligned extension envelope scanner."},
    {"encode_step_submit",       py_encode_step_submit,       METH_O,       "Fast C encode_step_submit (Tag 1)."},
    {"decode_step_submit",       py_decode_step_submit,       METH_O,       "Fast C decode_step_submit (Tag 1)."},
    {"encode_step_done",         py_encode_step_done,         METH_O,       "Fast C encode_step_done (Tag 2)."},
    {"decode_step_done",         py_decode_step_done,         METH_O,       "Fast C decode_step_done (Tag 2)."},
    {"encode_request_cancel",    py_encode_request_cancel,    METH_O,       "Fast C encode_request_cancel (Tag 5)."},
    {"decode_request_cancel",    py_decode_request_cancel,    METH_O,       "Fast C decode_request_cancel (Tag 5)."},
    {"encode_credit",            py_encode_credit,            METH_O,       "Fast C encode_credit (Tag 7)."},
    {"decode_credit",            py_decode_credit,            METH_O,       "Fast C decode_credit (Tag 7)."},
    {"encode_aux_done", py_encode_aux_done, METH_O, "Encode AuxDone."},
    {"decode_aux_done", py_decode_aux_done, METH_O, "Decode AuxDone."},
    {"encode_aux_cancel",        py_encode_aux_cancel,        METH_O,       "Fast C encode_aux_cancel (Tag 15)."},
    {"decode_aux_cancel",        py_decode_aux_cancel,        METH_O,       "Fast C decode_aux_cancel (Tag 15)."},
    {"encode_pressure",          py_encode_pressure,          METH_O,       "Fast C encode_pressure (Tag 16)."},
    {"decode_pressure",          py_decode_pressure,          METH_O,       "Fast C decode_pressure (Tag 16)."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef fast_ipc_module = {
    PyModuleDef_HEAD_INIT,
    "_fast_ipc",
    "C11 accelerated Keel engine contract SHM ring and binary wire codec.",
    -1,
    FastIpcMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__fast_ipc(void) {
    return PyModule_Create(&fast_ipc_module);
}
