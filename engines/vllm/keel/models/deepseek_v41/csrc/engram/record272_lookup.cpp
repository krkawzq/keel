// No-GIL C++20 Record272 Direct SHM Lookup + Persistent Threadpool + Async Worker.
//
// Bit-exact parity with Rust `crates/keel-models/src/deepseek_v41/engram/{hash.rs,table.rs}`
// and Python `Record272Hasher` / `Record272ShmLookup`.

#include "engram/engram_ops.h"

#include <ATen/ATen.h>
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace keel_deepseek_v41 {
namespace {

constexpr std::uint32_t kRecord272Bytes = 272u;
constexpr std::uint32_t kRecordsPerPage = 15u;
constexpr std::uint32_t kPageBytes = 4096u;
constexpr std::uint32_t kHeadDim = 256u;
constexpr std::uint32_t kScaleCols = 8u;
constexpr std::uint32_t kPackedBytes = kHeadDim + kScaleCols;  // 264
constexpr std::int64_t kDeadId = -1;

static inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

// Exact page-packed byte offset matching Rust `table.rs::record272_offset`:
//   (row / 15) * 4096 + (row % 15) * 272
// Magic multiplier 0x88888889ULL >> 35 is exact floor(row / 15) for all uint32_t.
static inline std::size_t record272_byte_offset(std::uint32_t row) noexcept {
    const std::uint32_t page =
        static_cast<std::uint32_t>((static_cast<std::uint64_t>(row) * 0x88888889ULL) >> 35);
    const std::uint32_t slot = row - page * kRecordsPerPage;
    return static_cast<std::size_t>(page) * kPageBytes +
           static_cast<std::size_t>(slot) * kRecord272Bytes;
}

static inline void prefetch_record264(const std::uint8_t* ptr) noexcept {
    // 264 bytes spans 5 cache lines (64 B each). Use non-temporal read hint (locality=0)
    // so random gathers across 100 GB Engram tables do not evict hot L1/L2 state.
    __builtin_prefetch(ptr, 0, 0);
    __builtin_prefetch(ptr + 64, 0, 0);
    __builtin_prefetch(ptr + 128, 0, 0);
    __builtin_prefetch(ptr + 192, 0, 0);
    __builtin_prefetch(ptr + 256, 0, 0);
}

enum class IntViewKind : std::uint8_t {
    I32 = 0,
    I64 = 1,
    U32 = 2,
};

// Fast integer read helper supporting int32, uint32, and int64 CPU tensors without copies.
struct IntView {
    const void* ptr{nullptr};
    std::int64_t len{0};
    IntViewKind kind{IntViewKind::I64};

    inline std::int64_t operator[](std::int64_t i) const noexcept {
        switch (kind) {
            case IntViewKind::I64:
                return static_cast<const std::int64_t*>(ptr)[i];
            case IntViewKind::U32:
                return static_cast<std::int64_t>(static_cast<const std::uint32_t*>(ptr)[i]);
            case IntViewKind::I32:
            default:
                return static_cast<std::int64_t>(static_cast<const std::int32_t*>(ptr)[i]);
        }
    }
};

static inline IntView make_int_view(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.device().is_cpu(), "engram_record272: ", name, " must be a CPU tensor");
    const auto dt = t.scalar_type();
    TORCH_CHECK(
        dt == at::kLong || dt == at::kInt || dt == at::kUInt32,
        "engram_record272: ", name, " must be int32, uint32, or int64");
    TORCH_CHECK(t.is_contiguous(), "engram_record272: ", name, " must be contiguous");
    const IntViewKind k = (dt == at::kLong)
                              ? IntViewKind::I64
                              : ((dt == at::kUInt32) ? IntViewKind::U32 : IntViewKind::I32);
    const std::size_t align = (k == IntViewKind::I64) ? alignof(std::int64_t) : alignof(std::uint32_t);
    if (t.numel() > 0) {
        TORCH_CHECK(
            (reinterpret_cast<std::uintptr_t>(t.data_ptr()) & (align - 1u)) == 0u,
            "engram_record272: ", name, " pointer must be ", align, "-byte aligned");
    }
    return IntView{t.data_ptr(), t.numel(), k};
}

static inline void validate_query_starts(
    const IntView& qv, std::int64_t num_tokens, const char* op) {
    if (num_tokens == 0 && qv.len == 1) {
        TORCH_CHECK(qv[0] == 0, op, ": query_starts[0] must be 0 (got ", qv[0], ")");
        return;
    }
    TORCH_CHECK(qv.len >= 2, op, ": query_starts must have >= 2 entries");
    TORCH_CHECK(qv[0] == 0, op, ": query_starts[0] must be 0 (got ", qv[0], ")");
    for (std::int64_t r = 0; r < qv.len - 1; ++r) {
        const std::int64_t s = qv[r];
        const std::int64_t e = qv[r + 1];
        TORCH_CHECK(
            s <= e,
            op, ": query_starts must be non-decreasing at index ", r,
            " (", s, " > ", e, ")");
    }
    TORCH_CHECK(
        qv[qv.len - 1] == num_tokens,
        op, ": query_starts[-1] (", qv[qv.len - 1], ") must equal num_tokens (", num_tokens, ")");
}

static inline void copy_to_i64_vec(const at::Tensor& t, const char* name, std::vector<std::int64_t>& dst) {
    at::Tensor tc = t.contiguous();
    IntView v = make_int_view(tc, name);
    dst.resize(static_cast<std::size_t>(v.len));
    if (v.kind == IntViewKind::I64) {
        if (v.len > 0) {
            std::memcpy(dst.data(), v.ptr, static_cast<std::size_t>(v.len) * sizeof(std::int64_t));
        }
    } else if (v.kind == IntViewKind::U32) {
        const auto* src = static_cast<const std::uint32_t*>(v.ptr);
        for (std::int64_t i = 0; i < v.len; ++i) {
            dst[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(src[i]);
        }
    } else {
        const auto* src = static_cast<const std::int32_t*>(v.ptr);
        for (std::int64_t i = 0; i < v.len; ++i) {
            dst[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(src[i]);
        }
    }
}

static inline std::int64_t read_parallel_min_work() {
    // Cached once per process on first call to avoid repeated getenv/parsing on the hot path.
    static const std::int64_t val = []() -> std::int64_t {
        const char* env = std::getenv("KEEL_DEEPSEEK_V41_REC272_PAR_MIN_WORK");
        if (env && env[0]) {
            char* end = nullptr;
            errno = 0;
            const long long parsed = std::strtoll(env, &end, 10);
            if (errno == 0 && end != env && *end == '\0' && parsed >= 1) {
                return static_cast<std::int64_t>(parsed);
            }
        }
        // Avoid futex worker wakeups for small batches where single-thread
        // prefetched gathers complete faster than kernel thread wakeup latency.
        return 64;
    }();
    return val;
}

// ---------------------------------------------------------------------------
// Lightweight persistent threadpool (spin-then-sleep, zero per-call spawn cost)
// ---------------------------------------------------------------------------

class PersistentGatherPool {
public:
    explicit PersistentGatherPool(int num_threads) {
        int helpers = std::max(0, num_threads - 1);
        workers_.reserve(static_cast<std::size_t>(helpers));
        for (int i = 0; i < helpers; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i + 1); });
        }
    }

    ~PersistentGatherPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            shutdown_ = true;
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    int num_threads() const noexcept { return static_cast<int>(workers_.size()) + 1; }

    template <typename Fn>
    void parallel_for(int total_tasks, Fn&& fn) {
        if (total_tasks <= 1 || workers_.empty()) {
            for (int t = 0; t < total_tasks; ++t) {
                fn(t);
            }
            return;
        }
        const int active_threads = std::min(total_tasks, num_threads());
        const int helper_count = active_threads - 1;
        if (helper_count <= 0) {
            for (int t = 0; t < total_tasks; ++t) {
                fn(t);
            }
            return;
        }

        // Only one caller executes on the pool at a time per store.
        std::unique_lock<std::mutex> exec_lk(exec_mu_);

        struct Context {
            Fn* fn;
            int total_tasks;
            std::atomic<int> next_task;
        } ctx{&fn, total_tasks, {1}};

        auto trampoline = [](void* raw, int /*tid*/) {
            auto* c = static_cast<Context*>(raw);
            while (true) {
                int idx = c->next_task.fetch_add(1, std::memory_order_relaxed);
                if (idx >= c->total_tasks) break;
                (*c->fn)(idx);
            }
        };

        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = trampoline;
            cur_ctx_ = &ctx;
            active_helpers_ = helper_count;
            remaining_.store(helper_count, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();

        // Caller participates as worker 0 (starts with task 0, then steals remaining).
        fn(0);
        trampoline(&ctx, 0);

        // Wait for helpers to complete.
        while (remaining_.load(std::memory_order_acquire) != 0) {
            cpu_pause();
        }
        cur_fn_ = nullptr;
        cur_ctx_ = nullptr;
    }

private:
    void worker_loop(int worker_id) {
        std::uint64_t seen_gen = 0;
        while (true) {
            // Brief spin for low-latency back-to-back steps.
            std::uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen_gen) {
                for (int spin = 0; spin < 512; ++spin) {
                    cpu_pause();
                    g = gen_.load(std::memory_order_acquire);
                    if (g != seen_gen) break;
                }
            }
            // A helper excluded from one generation may wake after the next
            // publication. Select the generation and its participants together.
            std::unique_lock<std::mutex> lk(mu_);
            if (g == seen_gen) {
                cv_.wait(lk, [&]() {
                    return shutdown_ || gen_.load(std::memory_order_acquire) != seen_gen;
                });
            }
            if (shutdown_) return;
            seen_gen = gen_.load(std::memory_order_acquire);
            if (worker_id > active_helpers_) continue;
            auto fn = cur_fn_;
            void* ctx = cur_ctx_;
            lk.unlock();
            fn(ctx, worker_id);
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }

    std::mutex exec_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
    std::atomic<std::uint64_t> gen_{0};
    std::atomic<int> remaining_{0};
    void (*cur_fn_)(void*, int){nullptr};
    void* cur_ctx_{nullptr};
    int active_helpers_{0};
    bool shutdown_{false};
};

// ---------------------------------------------------------------------------
// Record272Store: immutable hash tables + SHM layer pointers + async worker
// ---------------------------------------------------------------------------

enum class AsyncJobStatus : std::uint8_t {
    Ok = 0,
    Aborted = 1,
    TimedOut = 2,
    Error = 3,
};

struct AsyncInputs {
    std::vector<std::int64_t> query_starts;
    std::vector<std::int64_t> positions;
    std::vector<std::int64_t> lookback_tokens;
    std::vector<std::int64_t> tokens_copy;

    AsyncInputs() = default;
    explicit AsyncInputs(std::size_t requests) {
        query_starts.reserve(requests + 1);
        positions.reserve(requests * 6);
        lookback_tokens.reserve(requests * 3);
        tokens_copy.reserve(requests * 6);
    }
};

struct AsyncJob : AsyncInputs {
    // Keep tensor storage alive while the worker uses its raw addresses.
    at::Tensor source, rows, mask, flags, abort_flag;
    std::int64_t job_id{0};
    bool is_fused_handoff{false};
    const FusedEngramHandoff* handoff_slot_ptr{nullptr};
    const std::int32_t* abort_flag_ptr{nullptr};
    std::uint64_t submit_abort_epoch{0};
    // Signal failed layer flags before the engine's progress deadline.
    std::int64_t timeout_ms{10000};

    // When cuda_d2h_event != nullptr, tokens are read from `tokens_pin_ptr` AFTER event completes.
    const void* tokens_pin_ptr{nullptr};
    std::int64_t num_tokens{0};
    IntViewKind tokens_pin_kind{IntViewKind::I64};
    cudaEvent_t cuda_d2h_event{nullptr};

    std::uint8_t* out_rows_ptr{nullptr};
    std::int64_t out_rows_cap_tokens{0};
    std::uint8_t* out_mask_ptr{nullptr};
    std::int64_t out_mask_cap{0};
    std::uint32_t* ready_flags_ptr{nullptr};
    std::int64_t ready_flags_len{0};
    std::uint32_t target_seq{0};
};

struct Record272Store {
    int num_layers{0};
    int max_ngram_size{0};
    int n_heads{0};
    int n_hash_cols{0};
    int head_dim{0};
    int lookback_depth{0};
    std::int64_t pad_compressed_id{0};

    std::vector<std::int64_t> layer_ids;
    std::vector<std::uint64_t> num_embeddings;
    std::vector<std::int64_t> source_lut;
    std::vector<std::int64_t> dead_tokens_oob;
    std::vector<std::uint64_t> multipliers;  // [L * max_ngram_size]
    std::vector<std::int64_t> primes;        // [L * n_hash_cols]
    std::vector<std::int64_t> offsets;       // [L * n_hash_cols]
    std::vector<const std::uint8_t*> table_ptrs;
    std::vector<std::size_t> table_byte_lens;

    PersistentGatherPool pool;

    // Dedicated async background dispatcher thread for Layer-0 window hiding.
    std::mutex async_mu;
    std::condition_variable async_cv;
    std::condition_variable async_done_cv;
    // Recycle only the owned input vectors. Tensor references and borrowed
    // addresses belong to one job and must be released after its completion.
    AsyncInputs input_cache[2]{AsyncInputs(128), AsyncInputs(128)};
    std::vector<AsyncJob> async_queue{2};
    std::size_t queue_head{0};
    std::size_t queue_size{0};
    std::int64_t next_job_id{1};
    std::atomic<std::int64_t> completed_job_id{0};
    std::atomic<bool> async_shutdown_flag{false};
    std::atomic<std::uint64_t> fused_abort_epoch{0};
    std::deque<std::pair<std::int64_t, std::string>> async_errors;
    std::atomic<AsyncJobStatus> last_job_status{AsyncJobStatus::Ok};
    bool async_shutdown{false};
    std::thread async_thread;

    explicit Record272Store(int num_threads)
        : pool(std::max(1, num_threads)),
          async_thread([this]() { async_worker_loop(); }) {}

    void acquire_inputs(AsyncJob& job) {
        std::lock_guard<std::mutex> lk(async_mu);
        static_cast<AsyncInputs&>(job) = std::move(input_cache[next_job_id & 1]);
    }

    std::int64_t enqueue(AsyncJob job) {
        std::unique_lock<std::mutex> lk(async_mu);
        TORCH_CHECK(!async_shutdown_flag.load(std::memory_order_acquire),
                    "engram_record272: store is closing");
        job.job_id = next_job_id;
        job.submit_abort_epoch = fused_abort_epoch.load(std::memory_order_acquire);
        if (queue_size == async_queue.size()) {
            std::vector<AsyncJob> grown(queue_size * 2);
            for (std::size_t i = 0; i < queue_size; ++i) {
                grown[i] = std::move(async_queue[(queue_head + i) % queue_size]);
            }
            async_queue.swap(grown);
            queue_head = 0;
        }
        async_queue[(queue_head + queue_size) % async_queue.size()] = std::move(job);
        ++queue_size;
        const auto id = next_job_id++;
        lk.unlock();
        async_cv.notify_one();
        return id;
    }

    ~Record272Store() {
        async_shutdown_flag.store(true, std::memory_order_release);
        fused_abort_epoch.fetch_add(1, std::memory_order_acq_rel);
        {
            std::lock_guard<std::mutex> lk(async_mu);
            async_shutdown = true;
        }
        async_cv.notify_all();
        if (async_thread.joinable()) {
            async_thread.join();
        }
    }

    inline std::int64_t compressed_source(std::int64_t tok) const noexcept {
        if (tok >= 0 && static_cast<std::size_t>(tok) < source_lut.size()) {
            return source_lut[static_cast<std::size_t>(tok)];
        }
        for (std::int64_t dt : dead_tokens_oob) {
            if (tok == dt) return kDeadId;
        }
        return pad_compressed_id;
    }

    // Precompute owning request & compressed shift values once across all layers for [0..T).
    // Returns active count (number of non-dead tokens).
    void prepare_tokens_meta(
        const IntView& qstarts,
        const IntView& positions,
        const IntView& lookback,
        const IntView& tokens,
        std::int64_t num_tokens,
        std::vector<std::int32_t>& tok_req,
        std::vector<std::int64_t>& tok_sources,
        std::vector<std::int64_t>& shift_values,  // [num_tokens * max_ngram_size]
        std::uint8_t* out_mask_ptr,
        std::int64_t out_mask_cap) const {
        const std::int64_t num_reqs = qstarts.len - 1;
        tok_req.assign(static_cast<std::size_t>(num_tokens), 0);
        for (std::int64_t r = 0; r < num_reqs; ++r) {
            const std::int64_t s = std::max<std::int64_t>(0, qstarts[r]);
            const std::int64_t e = std::min<std::int64_t>(qstarts[r + 1], num_tokens);
            for (std::int64_t t = s; t < e; ++t) {
                tok_req[static_cast<std::size_t>(t)] = static_cast<std::int32_t>(r);
            }
        }

        tok_sources.resize(static_cast<std::size_t>(num_tokens));
        for (std::int64_t t = 0; t < num_tokens; ++t) {
            const std::int64_t src = compressed_source(tokens[t]);
            tok_sources[static_cast<std::size_t>(t)] = src;
            if (out_mask_ptr != nullptr && t < out_mask_cap) {
                out_mask_ptr[t] = (src != kDeadId) ? 1u : 0u;
            }
        }

        shift_values.resize(static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(max_ngram_size));
        for (std::int64_t t = 0; t < num_tokens; ++t) {
            const std::int64_t req_idx = tok_req[static_cast<std::size_t>(t)];
            const std::int64_t chunk_tok0 = std::min<std::int64_t>(
                std::max<std::int64_t>(0, qstarts[req_idx]), num_tokens - 1);
            const std::int64_t chunk_start_pos = positions[chunk_tok0];
            const std::int64_t pos = positions[t];

            bool blocked = false;
            std::int64_t* sv_row =
                shift_values.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(max_ngram_size);
            for (int shift = 0; shift < max_ngram_size; ++shift) {
                const std::int64_t lb_pos = pos - static_cast<std::int64_t>(shift);
                std::int64_t src = pad_compressed_id;
                if (lb_pos >= chunk_start_pos) {
                    const std::int64_t b_idx = (t >= shift) ? (t - shift) : 0;
                    src = tok_sources[static_cast<std::size_t>(b_idx)];
                } else {
                    const std::int64_t col = chunk_start_pos - 1 - lb_pos;
                    if (col >= 0 && col < static_cast<std::int64_t>(lookback_depth)) {
                        const std::int64_t wtok =
                            lookback[req_idx * static_cast<std::int64_t>(lookback_depth) + col];
                        if (wtok >= 0) {
                            src = compressed_source(wtok);
                        }
                    }
                }
                if (lb_pos < 0 || src == kDeadId) {
                    blocked = true;
                }
                sv_row[shift] = blocked ? pad_compressed_id : src;
            }
        }
    }

    // Hash + gather one layer `l_idx` for tokens `[tok_start, tok_end)` into `layer_dst`.
    void gather_layer_range(
        int l_idx,
        std::int64_t tok_start,
        std::int64_t tok_end,
        const std::int64_t* shift_values,
        std::uint8_t* layer_dst) const {
        const std::uint64_t* mults =
            multipliers.data() + static_cast<std::size_t>(l_idx) * static_cast<std::size_t>(max_ngram_size);
        const std::int64_t* p_row =
            primes.data() + static_cast<std::size_t>(l_idx) * static_cast<std::size_t>(n_hash_cols);
        const std::int64_t* o_row =
            offsets.data() + static_cast<std::size_t>(l_idx) * static_cast<std::size_t>(n_hash_cols);
        const std::uint8_t* table = table_ptrs[static_cast<std::size_t>(l_idx)];
        const std::uint64_t max_emb = num_embeddings[static_cast<std::size_t>(l_idx)];
        const std::size_t token_stride =
            static_cast<std::size_t>(n_hash_cols) * static_cast<std::size_t>(kPackedBytes);

        std::uint32_t stack_rids[64];
        std::vector<std::uint32_t> heap_rids;
        std::uint32_t* rids = stack_rids;
        if (n_hash_cols > 64) {
            heap_rids.resize(static_cast<std::size_t>(n_hash_cols));
            rids = heap_rids.data();
        }

        constexpr int kPrefetchDist = 4;

        for (std::int64_t t = tok_start; t < tok_end; ++t) {
            const std::int64_t* sv =
                shift_values + static_cast<std::size_t>(t) * static_cast<std::size_t>(max_ngram_size);
            std::uint64_t rolling = 0;
            for (int shift = 0; shift < max_ngram_size; ++shift) {
                rolling ^= static_cast<std::uint64_t>(sv[shift]) * mults[shift];
                if (shift > 0) {
                    const std::int64_t rolling_i64 = static_cast<std::int64_t>(rolling);
                    const int base_col = (shift - 1) * n_heads;
                    for (int h = 0; h < n_heads; ++h) {
                        const int col = base_col + h;
                        const std::int64_t p = p_row[col];
                        std::int64_t rem = rolling_i64 % p;
                        if (rem < 0) rem += p;
                        std::uint64_t rid = static_cast<std::uint64_t>(rem + o_row[col]);
                        if (rid >= max_emb) rid = max_emb - 1;
                        rids[col] = static_cast<std::uint32_t>(rid);
                    }
                }
            }

            // Prime software prefetch pipeline for the first few columns.
            const int prime_end = std::min(kPrefetchDist, n_hash_cols);
            for (int c = 0; c < prime_end; ++c) {
                prefetch_record264(table + record272_byte_offset(rids[c]));
            }

            std::uint8_t* dst_tok = layer_dst + static_cast<std::size_t>(t) * token_stride;
            for (int c = 0; c < n_hash_cols; ++c) {
                if (c + kPrefetchDist < n_hash_cols) {
                    prefetch_record264(table + record272_byte_offset(rids[c + kPrefetchDist]));
                }
                const std::uint8_t* src_rec = table + record272_byte_offset(rids[c]);
                std::memcpy(dst_tok + static_cast<std::size_t>(c) * kPackedBytes, src_rec, kPackedBytes);
            }
        }
    }

    void gather_layer(
        int l_idx,
        std::int64_t num_tokens,
        const std::int64_t* shift_values,
        std::uint8_t* layer_dst) {
        if (num_tokens <= 0) return;
        const std::int64_t par_min = read_parallel_min_work();
        if (num_tokens <= par_min || pool.num_threads() <= 1) {
            gather_layer_range(l_idx, 0, num_tokens, shift_values, layer_dst);
            return;
        }
        const int n_threads = std::min<int>(pool.num_threads(), static_cast<int>(num_tokens));
        const std::int64_t chunk = (num_tokens + n_threads - 1) / n_threads;
        pool.parallel_for(n_threads, [&](int tid) {
            const std::int64_t s = static_cast<std::int64_t>(tid) * chunk;
            const std::int64_t e = std::min<std::int64_t>(s + chunk, num_tokens);
            if (s < e) {
                gather_layer_range(l_idx, s, e, shift_values, layer_dst);
            }
        });
    }

    void gather_all_layers(
        std::int64_t num_tokens,
        std::int64_t out_rows_cap_tokens,
        const std::int64_t* shift_values,
        std::uint8_t* out_rows_ptr) {
        if (num_tokens <= 0) return;
        const std::size_t layer_stride =
            static_cast<std::size_t>(out_rows_cap_tokens) *
            static_cast<std::size_t>(n_hash_cols) * static_cast<std::size_t>(kPackedBytes);
        const std::int64_t total_work = static_cast<std::int64_t>(num_layers) * num_tokens;
        const std::int64_t par_min = read_parallel_min_work();
        if (total_work <= par_min || pool.num_threads() <= 1) {
            for (int l = 0; l < num_layers; ++l) {
                gather_layer_range(
                    l, 0, num_tokens, shift_values,
                    out_rows_ptr + static_cast<std::size_t>(l) * layer_stride);
            }
            return;
        }
        // Split across (layer, token) chunks for balanced utilization even at B=8..16.
        const int n_threads = std::min<int>(pool.num_threads(), static_cast<int>(total_work));
        const std::int64_t work_per_task = (total_work + n_threads - 1) / n_threads;
        pool.parallel_for(n_threads, [&](int tid) {
            const std::int64_t w0 = static_cast<std::int64_t>(tid) * work_per_task;
            const std::int64_t w1 = std::min<std::int64_t>(w0 + work_per_task, total_work);
            std::int64_t cur = w0;
            while (cur < w1) {
                const int l = static_cast<int>(cur / num_tokens);
                const std::int64_t t0 = cur - static_cast<std::int64_t>(l) * num_tokens;
                const std::int64_t t1 = std::min<std::int64_t>(num_tokens, t0 + (w1 - cur));
                gather_layer_range(
                    l, t0, t1, shift_values,
                    out_rows_ptr + static_cast<std::size_t>(l) * layer_stride);
                cur += (t1 - t0);
            }
        });
    }

private:
    void async_worker_loop() {
        std::vector<std::int32_t> tok_req;
        std::vector<std::int64_t> tok_sources;
        std::vector<std::int64_t> shift_values;

        while (true) {
            AsyncJob job;
            {
                std::unique_lock<std::mutex> lk(async_mu);
                async_cv.wait(lk, [&]() { return async_shutdown || queue_size; });
                if (async_shutdown && !queue_size) return;
                job = std::move(async_queue[queue_head]);
                queue_head = (queue_head + 1) % async_queue.size();
                --queue_size;
            }

            std::string err;
            bool timed_out = false;
            AsyncJobStatus job_status = AsyncJobStatus::Ok;
            auto publish_ready_flags = [&](bool failed) {
                if (failed && job.out_mask_ptr != nullptr && job.out_mask_cap > 0) {
                    std::memset(job.out_mask_ptr, 0, static_cast<std::size_t>(job.out_mask_cap));
                }
                if (job.ready_flags_ptr != nullptr) {
                    const std::uint32_t flag_val =
                        (job.target_seq & kEngramReadyFlagSeqMask) |
                        (failed ? kEngramReadyFlagErrorBit : 0u);
                    std::atomic_thread_fence(std::memory_order_release);
                    for (int l = 0; l < num_layers && l < job.ready_flags_len; ++l) {
                        __atomic_store_n(job.ready_flags_ptr + l, flag_val, __ATOMIC_RELEASE);
                    }
                }
            };

            try {
                bool aborted = false;
                std::int64_t fused_qstarts[kFusedEngramMaxReqs + 1];
                std::int64_t fused_positions[kFusedEngramMaxReqs * kFusedEngramMaxVw];
                std::int64_t fused_tokens[kFusedEngramMaxReqs * kFusedEngramMaxVw];
                std::vector<std::int64_t> fused_lookback;
                IntView qv{};
                IntView pv{};
                IntView lv{};
                IntView tv{};

                if (job.is_fused_handoff) {
                    const auto deadline =
                        std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(std::max<std::int64_t>(1, job.timeout_ms));

                    std::uint32_t spin_iters = 0u;
                    while (true) {
                        if (async_shutdown_flag.load(std::memory_order_acquire) ||
                            fused_abort_epoch.load(std::memory_order_acquire) != job.submit_abort_epoch ||
                            (job.abort_flag_ptr != nullptr &&
                             __atomic_load_n(job.abort_flag_ptr, __ATOMIC_ACQUIRE) != 0)) {
                            aborted = true;
                            break;
                        }
                        const auto seq = __atomic_load_n(&job.handoff_slot_ptr->seq, __ATOMIC_ACQUIRE);
                        if (seq == job.target_seq) break;
                        if (seq > job.target_seq) {
                            throw std::runtime_error("engram_record272 fused handoff slot superseded");
                        }
                        if ((++spin_iters & 1023u) == 0u) {
                            if (std::chrono::steady_clock::now() >= deadline) {
                                timed_out = true;
                                throw std::runtime_error(
                                    "engram_record272 fused handoff timed out waiting for GPU seq " +
                                    std::to_string(job.target_seq));
                            }
                            if (spin_iters >= 65536u) {
                                std::this_thread::yield();
                            }
                        }
                        cpu_pause();
                    }

                    if (aborted) {
                        job_status = AsyncJobStatus::Aborted;
                        publish_ready_flags(/*failed=*/true);
                    } else {
                        // Snapshot the 384-byte pinned slot under acquire visibility before hashing.
                        FusedEngramHandoff snap;
                        std::memcpy(&snap, job.handoff_slot_ptr, sizeof(FusedEngramHandoff));

                        const std::int32_t num_reqs = snap.num_reqs;
                        const std::int32_t vw = snap.vw;
                        if (snap.seq != job.target_seq || num_reqs < 1 || num_reqs > kFusedEngramMaxReqs ||
                            vw < 2 || vw > kFusedEngramMaxVw) {
                            throw std::runtime_error(
                                "engram_record272 fused handoff invalid header: num_reqs=" +
                                std::to_string(num_reqs) + ", vw=" + std::to_string(vw));
                        }
                        const std::int64_t T =
                            static_cast<std::int64_t>(num_reqs) * static_cast<std::int64_t>(vw);
                        if (T > job.out_rows_cap_tokens || (job.mask.defined() && T > job.out_mask_cap)) {
                            throw std::runtime_error(
                                "engram_record272 fused handoff T=" + std::to_string(T) +
                                " exceeds rows or mask capacity");
                        }
                        fused_qstarts[0] = 0;
                        fused_lookback.assign(
                            static_cast<std::size_t>(num_reqs) * static_cast<std::size_t>(lookback_depth),
                            -1);
                        for (std::int32_t b = 0; b < num_reqs; ++b) {
                            fused_qstarts[b + 1] = static_cast<std::int64_t>(b + 1) * vw;
                            const std::int64_t pos0 = static_cast<std::int64_t>(snap.positions[b]);
                            for (std::int32_t k = 0; k < vw; ++k) {
                                const std::int32_t idx = b * vw + k;
                                fused_positions[idx] = pos0 + k;
                                fused_tokens[idx] = static_cast<std::int64_t>(snap.tokens[idx]);
                            }
                            const int copy_d = std::min(lookback_depth, kFusedEngramLookbackDepth);
                            for (int col = 0; col < copy_d; ++col) {
                                fused_lookback[static_cast<std::size_t>(b) * lookback_depth + col] =
                                    static_cast<std::int64_t>(
                                        snap.lookback[b * kFusedEngramLookbackDepth + col]);
                            }
                        }
                        qv = IntView{fused_qstarts, static_cast<std::int64_t>(num_reqs) + 1, IntViewKind::I64};
                        pv = IntView{fused_positions, T, IntViewKind::I64};
                        lv = IntView{fused_lookback.data(), static_cast<std::int64_t>(fused_lookback.size()), IntViewKind::I64};
                        tv = IntView{fused_tokens, T, IntViewKind::I64};
                    }
                } else {
                    // If tokens come from an in-flight async GPU->CPU D2H copy (SPEC_DRAFT),
                    // spin-poll the CUDA event cleanly with zero GIL before reading tokens!
                    if (job.cuda_d2h_event != nullptr) {
                        const auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::milliseconds(job.timeout_ms);
                        std::uint32_t spins = 0;
                        while (true) {
                            cudaError_t st = cudaEventQuery(job.cuda_d2h_event);
                            if (st == cudaSuccess) break;
                            if (st != cudaErrorNotReady) {
                                throw std::runtime_error(
                                    std::string("engram_record272 async D2H event error: ") +
                                    cudaGetErrorString(st));
                            }
                            if (async_shutdown_flag.load(std::memory_order_acquire)) {
                                aborted = true;
                                break;
                            }
                            if ((++spins & 255u) == 0) {
                                if (std::chrono::steady_clock::now() >= deadline) {
                                    timed_out = true;
                                    throw std::runtime_error(
                                        "engram_record272 timed out waiting for D2H job " +
                                        std::to_string(job.job_id) + " seq " +
                                        std::to_string(job.target_seq));
                                }
                                std::this_thread::yield();
                            }
                            cpu_pause();
                        }
                    }
                    if (aborted) {
                        job_status = AsyncJobStatus::Aborted;
                        publish_ready_flags(/*failed=*/true);
                    } else {
                        qv = IntView{job.query_starts.data(), static_cast<std::int64_t>(job.query_starts.size()), IntViewKind::I64};
                        pv = IntView{job.positions.data(), static_cast<std::int64_t>(job.positions.size()), IntViewKind::I64};
                        lv = IntView{job.lookback_tokens.data(), static_cast<std::int64_t>(job.lookback_tokens.size()), IntViewKind::I64};
                        tv = (job.cuda_d2h_event != nullptr)
                                 ? IntView{job.tokens_pin_ptr, job.num_tokens, job.tokens_pin_kind}
                                 : IntView{job.tokens_copy.data(), static_cast<std::int64_t>(job.tokens_copy.size()), IntViewKind::I64};
                    }
                }

                if (!aborted) {
                    const std::int64_t T = tv.len;
                    if (T > 0) {
                        prepare_tokens_meta(
                            qv, pv, lv, tv, T, tok_req, tok_sources, shift_values,
                            job.out_mask_ptr, job.out_mask_cap);
                    }

                    const std::size_t layer_stride =
                        static_cast<std::size_t>(job.out_rows_cap_tokens) *
                        static_cast<std::size_t>(n_hash_cols) * static_cast<std::size_t>(kPackedBytes);

                    // Pipeline per layer: gather Layer 0 (lid=1) FIRST and immediately release-signal
                    // GPU so Layer 1's dequant + wkv launches inside Layer 0 while we gather Layer 14!
                    for (int l = 0; l < num_layers; ++l) {
                        if (T > 0) {
                            gather_layer(
                                l, T, shift_values.data(),
                                job.out_rows_ptr + static_cast<std::size_t>(l) * layer_stride);
                        }
                        if (job.ready_flags_ptr != nullptr && l < job.ready_flags_len) {
                            std::atomic_thread_fence(std::memory_order_release);
                            __atomic_store_n(
                                job.ready_flags_ptr + l,
                                job.target_seq & kEngramReadyFlagSeqMask,
                                __ATOMIC_RELEASE);
                        }
                    }
                }
            } catch (const std::exception& ex) {
                err = ex.what();
                job_status = timed_out ? AsyncJobStatus::TimedOut : AsyncJobStatus::Error;
                // Release-store target_seq with error bit so waiting GPU kernels unblock
                // immediately without consuming stale rows or mask.
                publish_ready_flags(/*failed=*/true);
            }

            {
                std::lock_guard<std::mutex> lk(async_mu);
                last_job_status.store(job_status, std::memory_order_release);
                if (!err.empty()) {
                    async_errors.emplace_back(job.job_id, std::move(err));
                }
                if (!job.is_fused_handoff) {
                    input_cache[job.job_id & 1] = std::move(static_cast<AsyncInputs&>(job));
                }
                completed_job_id.store(job.job_id, std::memory_order_release);
            }
            async_done_cv.notify_all();
        }
    }
};

std::mutex g_store_mu;
std::unordered_map<std::int64_t, std::shared_ptr<Record272Store>> g_stores;
std::int64_t g_next_store_handle = 1;

static std::shared_ptr<Record272Store> get_store(std::int64_t handle) {
    std::lock_guard<std::mutex> lk(g_store_mu);
    auto it = g_stores.find(handle);
    TORCH_CHECK(it != g_stores.end(), "engram_record272: invalid handle ", handle);
    return it->second;
}

}  // namespace

std::int64_t engram_record272_create(
    const at::Tensor& layer_ids,
    const at::Tensor& num_embeddings,
    std::int64_t max_ngram_size,
    std::int64_t n_heads,
    std::int64_t head_dim,
    std::int64_t pad_compressed_id,
    const at::Tensor& source_lut,
    const at::Tensor& dead_tokens_oob,
    const at::Tensor& multipliers,
    const at::Tensor& primes,
    const at::Tensor& offsets,
    const at::Tensor& table_ptrs,
    const at::Tensor& table_byte_lens,
    std::int64_t num_threads) {
    TORCH_CHECK(max_ngram_size >= 2 && n_heads > 0, "engram_record272_create: invalid ngram/heads");
    TORCH_CHECK(head_dim == static_cast<std::int64_t>(kHeadDim),
                "engram_record272_create: Record272 requires head_dim=256, got ", head_dim);

    std::vector<std::int64_t> lids, nembs, lut, dead_oob, mults_i64, prm, off, ptrs, blens;
    copy_to_i64_vec(layer_ids, "layer_ids", lids);
    copy_to_i64_vec(num_embeddings, "num_embeddings", nembs);
    copy_to_i64_vec(source_lut, "source_lut", lut);
    copy_to_i64_vec(dead_tokens_oob, "dead_tokens_oob", dead_oob);
    copy_to_i64_vec(multipliers, "multipliers", mults_i64);
    copy_to_i64_vec(primes, "primes", prm);
    copy_to_i64_vec(offsets, "offsets", off);
    copy_to_i64_vec(table_ptrs, "table_ptrs", ptrs);
    copy_to_i64_vec(table_byte_lens, "table_byte_lens", blens);

    const int L = static_cast<int>(lids.size());
    const int n_hash_cols = static_cast<int>((max_ngram_size - 1) * n_heads);
    TORCH_CHECK(L > 0, "engram_record272_create: layer_ids must be non-empty");
    TORCH_CHECK(static_cast<int>(nembs.size()) == L, "engram_record272_create: num_embeddings len mismatch");
    TORCH_CHECK(static_cast<int>(ptrs.size()) == L && static_cast<int>(blens.size()) == L,
                "engram_record272_create: table_ptrs/table_byte_lens len mismatch");
    TORCH_CHECK(static_cast<int>(mults_i64.size()) == L * max_ngram_size,
                "engram_record272_create: multipliers size mismatch");
    TORCH_CHECK(static_cast<int>(prm.size()) == L * n_hash_cols &&
                    static_cast<int>(off.size()) == L * n_hash_cols,
                "engram_record272_create: primes/offsets size mismatch");

    int eff_threads = static_cast<int>(num_threads);
    if (eff_threads <= 0) {
        unsigned hw = std::thread::hardware_concurrency();
        eff_threads = std::max(1, std::min(8, static_cast<int>(hw / 8)));
    }

    auto store = std::make_shared<Record272Store>(eff_threads);
    store->num_layers = L;
    store->max_ngram_size = static_cast<int>(max_ngram_size);
    store->n_heads = static_cast<int>(n_heads);
    store->n_hash_cols = n_hash_cols;
    store->head_dim = static_cast<int>(head_dim);
    store->lookback_depth = static_cast<int>(max_ngram_size - 1);
    store->pad_compressed_id = pad_compressed_id;
    store->layer_ids = std::move(lids);
    store->source_lut = std::move(lut);
    store->dead_tokens_oob = std::move(dead_oob);
    store->primes = std::move(prm);
    store->offsets = std::move(off);

    store->multipliers.resize(mults_i64.size());
    for (std::size_t i = 0; i < mults_i64.size(); ++i) {
        store->multipliers[i] = static_cast<std::uint64_t>(mults_i64[i]);
    }
    store->num_embeddings.resize(static_cast<std::size_t>(L));
    store->table_ptrs.resize(static_cast<std::size_t>(L));
    store->table_byte_lens.resize(static_cast<std::size_t>(L));
    for (int l = 0; l < L; ++l) {
        TORCH_CHECK(nembs[static_cast<std::size_t>(l)] > 0, "num_embeddings must be positive");
        TORCH_CHECK(ptrs[static_cast<std::size_t>(l)] != 0, "null Record272 table pointer");
        const std::uint64_t ne = static_cast<std::uint64_t>(nembs[static_cast<std::size_t>(l)]);
        const std::size_t min_bytes =
            ((ne + kRecordsPerPage - 1) / kRecordsPerPage) * kPageBytes;
        TORCH_CHECK(static_cast<std::size_t>(blens[static_cast<std::size_t>(l)]) >= min_bytes,
                    "Record272 table byte_len too small for layer ", l);
        store->num_embeddings[static_cast<std::size_t>(l)] = ne;
        store->table_ptrs[static_cast<std::size_t>(l)] =
            reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(ptrs[static_cast<std::size_t>(l)]));
        store->table_byte_lens[static_cast<std::size_t>(l)] =
            static_cast<std::size_t>(blens[static_cast<std::size_t>(l)]);
    }

    std::lock_guard<std::mutex> lk(g_store_mu);
    const std::int64_t h = g_next_store_handle++;
    g_stores.emplace(h, std::move(store));
    return h;
}

void engram_record272_close(std::int64_t handle) {
    std::shared_ptr<Record272Store> dead;
    {
        std::lock_guard<std::mutex> lk(g_store_mu);
        auto it = g_stores.find(handle);
        if (it != g_stores.end()) {
            dead = std::move(it->second);
            g_stores.erase(it);
        }
    }
    if (dead) {
        dead->async_shutdown_flag.store(true, std::memory_order_release);
        dead->fused_abort_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    // Destroy outside global lock so async thread joins cleanly.
}

std::int64_t engram_record272_gather_into_pinned(
    std::int64_t handle,
    const at::Tensor& query_starts,
    const at::Tensor& positions,
    const at::Tensor& lookback_tokens,
    const at::Tensor& tokens,
    const at::Tensor& out_rows,
    const c10::optional<at::Tensor>& out_mask,
    std::int64_t layer_idx) {
    auto store = get_store(handle);

    at::Tensor qs_c = query_starts.contiguous();
    at::Tensor pos_c = positions.contiguous();
    at::Tensor lb_c = lookback_tokens.contiguous();
    at::Tensor tok_c = tokens.contiguous();
    IntView qv = make_int_view(qs_c, "query_starts");
    IntView pv = make_int_view(pos_c, "positions");
    IntView lv = make_int_view(lb_c, "lookback_tokens");
    IntView tv = make_int_view(tok_c, "tokens");

    const std::int64_t num_tokens = tv.len;
    TORCH_CHECK(pv.len == num_tokens, "engram_record272_gather: positions len mismatch");
    validate_query_starts(qv, num_tokens, "engram_record272_gather");
    const std::int64_t num_reqs = qv.len - 1;
    TORCH_CHECK(lv.len == num_reqs * store->lookback_depth,
                "engram_record272_gather: lookback_tokens len mismatch");

    TORCH_CHECK(out_rows.device().is_cpu() && out_rows.is_contiguous() &&
                    out_rows.scalar_type() == at::kByte,
                "engram_record272_gather: out_rows must be contiguous CPU uint8");

    const bool single_layer = (layer_idx >= 0);
    std::uint8_t* rows_ptr = out_rows.data_ptr<std::uint8_t>();
    std::int64_t cap_tokens = 0;
    if (single_layer) {
        TORCH_CHECK(layer_idx < store->num_layers, "engram_record272_gather: layer_idx out of range");
        if (out_rows.dim() == 3) {
            TORCH_CHECK(out_rows.size(1) == store->n_hash_cols &&
                            out_rows.size(2) == static_cast<std::int64_t>(kPackedBytes),
                        "engram_record272_gather: 3D out_rows shape mismatch");
            cap_tokens = out_rows.size(0);
        } else {
            TORCH_CHECK(out_rows.dim() == 4 && out_rows.size(0) > layer_idx &&
                            out_rows.size(2) == store->n_hash_cols &&
                            out_rows.size(3) == static_cast<std::int64_t>(kPackedBytes),
                        "engram_record272_gather: 4D out_rows shape mismatch");
            cap_tokens = out_rows.size(1);
            rows_ptr += static_cast<std::size_t>(layer_idx) *
                        static_cast<std::size_t>(cap_tokens) *
                        static_cast<std::size_t>(store->n_hash_cols) *
                        static_cast<std::size_t>(kPackedBytes);
        }
    } else {
        TORCH_CHECK(out_rows.dim() == 4 && out_rows.size(0) >= store->num_layers &&
                        out_rows.size(2) == store->n_hash_cols &&
                        out_rows.size(3) == static_cast<std::int64_t>(kPackedBytes),
                    "engram_record272_gather: out_rows must have shape [>=L, >=T, C, 264]");
        cap_tokens = out_rows.size(1);
    }
    TORCH_CHECK(cap_tokens >= num_tokens, "engram_record272_gather: out_rows token capacity too small");

    std::uint8_t* mask_ptr = nullptr;
    std::int64_t mask_cap = 0;
    if (out_mask.has_value() && out_mask->defined()) {
        TORCH_CHECK(out_mask->device().is_cpu() && out_mask->is_contiguous() &&
                        (out_mask->scalar_type() == at::kBool || out_mask->scalar_type() == at::kByte),
                    "engram_record272_gather: out_mask must be contiguous CPU bool/uint8");
        TORCH_CHECK(out_mask->numel() >= num_tokens, "engram_record272_gather: out_mask too small");
        mask_ptr = static_cast<std::uint8_t*>(out_mask->data_ptr());
        mask_cap = out_mask->numel();
    }

    if (num_tokens == 0) return 0;

    // Reusable thread-local scratch avoids heap allocations on every step!
    thread_local std::vector<std::int32_t> tl_tok_req;
    thread_local std::vector<std::int64_t> tl_tok_sources;
    thread_local std::vector<std::int64_t> tl_shift_values;

    store->prepare_tokens_meta(
        qv, pv, lv, tv, num_tokens, tl_tok_req, tl_tok_sources, tl_shift_values,
        mask_ptr, mask_cap);

    if (single_layer) {
        store->gather_layer(
            static_cast<int>(layer_idx), num_tokens, tl_shift_values.data(), rows_ptr);
    } else {
        store->gather_all_layers(num_tokens, cap_tokens, tl_shift_values.data(), rows_ptr);
    }
    return num_tokens;
}

std::int64_t engram_record272_submit_async(
    std::int64_t handle,
    const at::Tensor& query_starts,
    const at::Tensor& positions,
    const at::Tensor& lookback_tokens,
    const at::Tensor& tokens,
    const at::Tensor& out_rows,
    const c10::optional<at::Tensor>& out_mask,
    const at::Tensor& ready_flags,
    std::int64_t target_seq,
    std::int64_t cuda_d2h_event_ptr) {
    auto store = get_store(handle);

    TORCH_CHECK(out_rows.device().is_cpu() && out_rows.is_contiguous() &&
                    out_rows.scalar_type() == at::kByte && out_rows.dim() == 4 &&
                    out_rows.size(0) >= store->num_layers &&
                    out_rows.size(2) == store->n_hash_cols &&
                    out_rows.size(3) == static_cast<std::int64_t>(kPackedBytes),
                "engram_record272_submit_async: invalid out_rows");
    TORCH_CHECK(ready_flags.device().is_cpu() && ready_flags.is_contiguous() &&
                    (ready_flags.scalar_type() == at::kInt || ready_flags.scalar_type() == at::kUInt32) &&
                    ready_flags.numel() >= store->num_layers,
                "engram_record272_submit_async: ready_flags must be contiguous CPU int32/uint32 [>=L]");
    if (ready_flags.numel() > 0) {
        TORCH_CHECK(
            (reinterpret_cast<std::uintptr_t>(ready_flags.data_ptr()) & (alignof(std::uint32_t) - 1u)) == 0u,
            "engram_record272_submit_async: ready_flags pointer must be 4-byte aligned");
    }

    AsyncJob job;
    store->acquire_inputs(job);
    job.rows = out_rows;
    job.flags = ready_flags;
    job.mask = out_mask.value_or(at::Tensor{});
    copy_to_i64_vec(query_starts, "query_starts", job.query_starts);
    copy_to_i64_vec(positions, "positions", job.positions);
    copy_to_i64_vec(lookback_tokens, "lookback_tokens", job.lookback_tokens);

    if (cuda_d2h_event_ptr != 0) {
        IntView tv = make_int_view(tokens, "tokens");
        job.source = tokens;
        job.tokens_pin_ptr = tv.ptr;
        job.num_tokens = tv.len;
        job.tokens_pin_kind = tv.kind;
        job.cuda_d2h_event = reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(cuda_d2h_event_ptr));
    } else {
        copy_to_i64_vec(tokens, "tokens", job.tokens_copy);
        job.num_tokens = static_cast<std::int64_t>(job.tokens_copy.size());
    }

    TORCH_CHECK(static_cast<std::int64_t>(job.positions.size()) == job.num_tokens,
                "engram_record272_submit_async: positions len mismatch");
    validate_query_starts(
        IntView{job.query_starts.data(), static_cast<std::int64_t>(job.query_starts.size()), IntViewKind::I64},
        job.num_tokens,
        "engram_record272_submit_async");
    TORCH_CHECK(static_cast<std::int64_t>(job.lookback_tokens.size()) ==
                    (static_cast<std::int64_t>(job.query_starts.size()) - 1) * store->lookback_depth,
                "engram_record272_submit_async: lookback_tokens len mismatch");
    TORCH_CHECK(out_rows.size(1) >= job.num_tokens,
                "engram_record272_submit_async: out_rows capacity too small");

    job.out_rows_ptr = out_rows.data_ptr<std::uint8_t>();
    job.out_rows_cap_tokens = out_rows.size(1);
    if (out_mask.has_value() && out_mask->defined()) {
        TORCH_CHECK(out_mask->device().is_cpu() && out_mask->is_contiguous() &&
                        (out_mask->scalar_type() == at::kBool || out_mask->scalar_type() == at::kByte) &&
                        out_mask->numel() >= job.num_tokens,
                    "engram_record272_submit_async: invalid out_mask");
        job.out_mask_ptr = static_cast<std::uint8_t*>(out_mask->data_ptr());
        job.out_mask_cap = out_mask->numel();
    }
    TORCH_CHECK(target_seq >= 0 && target_seq <= 0x7FFFFFFFLL,
                "engram_record272_submit_async: target_seq must be in [0, 2^31-1]");
    job.ready_flags_ptr = static_cast<std::uint32_t*>(ready_flags.data_ptr());
    job.ready_flags_len = ready_flags.numel();
    job.target_seq = static_cast<std::uint32_t>(target_seq) & kEngramReadyFlagSeqMask;

    return store->enqueue(std::move(job));
}

std::int64_t engram_record272_submit_b1_async(
    std::int64_t handle,
    std::int64_t pos0,
    std::int64_t width,
    std::int64_t n_active,
    std::int64_t anchor_token,
    torch::IntArrayRef lookback_tokens,
    const c10::optional<at::Tensor>& draft_tokens_ws,
    std::int64_t draft_slot,
    torch::IntArrayRef host_tokens,
    const at::Tensor& tokens_d2h_pin,
    std::int64_t lane,
    std::int64_t d2h_event_ptr,
    std::int64_t reads_done_event_ptr,
    const at::Tensor& out_rows,
    const c10::optional<at::Tensor>& out_mask,
    const at::Tensor& ready_flags,
    const at::Tensor& target_seq_pin,
    const at::Tensor& num_active_pin,
    std::int64_t target_seq,
    std::int64_t prev_job_id) {
    auto store = get_store(handle);

    TORCH_CHECK(width >= 1, "engram_record272_submit_b1_async: width must be >= 1");
    TORCH_CHECK(n_active >= 0 && n_active <= width,
                "engram_record272_submit_b1_async: n_active out of range");
    TORCH_CHECK(static_cast<int>(lookback_tokens.size()) == store->lookback_depth,
                "engram_record272_submit_b1_async: lookback_tokens len mismatch");
    TORCH_CHECK(target_seq >= 1 && target_seq <= 0x7FFFFFFFLL,
                "engram_record272_submit_b1_async: target_seq must be in [1, 2^31-1]");
    TORCH_CHECK(out_rows.device().is_cpu() && out_rows.is_contiguous() &&
                    out_rows.scalar_type() == at::kByte && out_rows.dim() == 4 &&
                    out_rows.size(0) >= store->num_layers &&
                    out_rows.size(1) >= width &&
                    out_rows.size(2) == store->n_hash_cols &&
                    out_rows.size(3) == static_cast<std::int64_t>(kPackedBytes),
                "engram_record272_submit_b1_async: invalid out_rows");
    TORCH_CHECK(ready_flags.device().is_cpu() && ready_flags.is_contiguous() &&
                    (ready_flags.scalar_type() == at::kInt || ready_flags.scalar_type() == at::kUInt32) &&
                    ready_flags.numel() >= store->num_layers &&
                    (reinterpret_cast<std::uintptr_t>(ready_flags.data_ptr()) & 3u) == 0u,
                "engram_record272_submit_b1_async: invalid ready_flags");
    TORCH_CHECK(target_seq_pin.device().is_cpu() && target_seq_pin.is_contiguous() &&
                    target_seq_pin.scalar_type() == at::kInt && target_seq_pin.numel() >= 1 &&
                    (reinterpret_cast<std::uintptr_t>(target_seq_pin.data_ptr()) & 3u) == 0u,
                "engram_record272_submit_b1_async: invalid target_seq_pin");
    TORCH_CHECK(num_active_pin.device().is_cpu() && num_active_pin.is_contiguous() &&
                    num_active_pin.scalar_type() == at::kInt && num_active_pin.numel() >= 1 &&
                    (reinterpret_cast<std::uintptr_t>(num_active_pin.data_ptr()) & 3u) == 0u,
                "engram_record272_submit_b1_async: invalid num_active_pin");

    std::uint8_t* mask_ptr = nullptr;
    std::int64_t mask_cap = 0;
    if (out_mask.has_value() && out_mask->defined()) {
        TORCH_CHECK(out_mask->device().is_cpu() && out_mask->is_contiguous() &&
                        (out_mask->scalar_type() == at::kBool || out_mask->scalar_type() == at::kByte) &&
                        out_mask->numel() >= width,
                    "engram_record272_submit_b1_async: invalid out_mask");
        mask_ptr = static_cast<std::uint8_t*>(out_mask->data_ptr());
        mask_cap = out_mask->numel();
    }

    const bool use_gpu_draft = (draft_slot >= 0);
    std::int32_t* lane_dst = nullptr;
    cudaEvent_t d2h_ev = nullptr;
    int gpu_dev = -1;

    // Validate all inputs and stream capture state before retiring prev_job_id,
    // mutating any pinned lane, or enqueueing asynchronous DMA.
    if (use_gpu_draft) {
        TORCH_CHECK(draft_tokens_ws.has_value() && draft_tokens_ws->defined() &&
                        draft_tokens_ws->is_cuda() && draft_tokens_ws->dim() == 2 &&
                        draft_tokens_ws->stride(1) == 1 &&
                        draft_tokens_ws->scalar_type() == at::kInt &&
                        draft_slot < draft_tokens_ws->size(0) &&
                        draft_tokens_ws->size(1) >= width - 1,
                    "engram_record272_submit_b1_async: invalid draft_tokens_ws/draft_slot");
        TORCH_CHECK(tokens_d2h_pin.device().is_cpu() && tokens_d2h_pin.is_contiguous() &&
                        tokens_d2h_pin.scalar_type() == at::kInt && tokens_d2h_pin.dim() == 2 &&
                        lane >= 0 && lane < tokens_d2h_pin.size(0) &&
                        tokens_d2h_pin.size(1) >= width &&
                        tokens_d2h_pin.is_pinned(),
                    "engram_record272_submit_b1_async: tokens_d2h_pin must be contiguous pinned int32");
        TORCH_CHECK(d2h_event_ptr != 0,
                    "engram_record272_submit_b1_async: non-zero d2h_event_ptr required for draft D2H");

        gpu_dev = draft_tokens_ws->get_device();
        const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(gpu_dev));
        const at::cuda::CUDAStream cuda_stream =
            at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(gpu_dev));
        cudaStream_t stream = cuda_stream.stream();

        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
        TORCH_CHECK(cap_err == cudaSuccess,
                    "engram_record272_submit_b1_async: cudaStreamIsCapturing failed: ",
                    cudaGetErrorString(cap_err));
        TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                    "engram_record272_submit_b1_async: unsupported during CUDA graph capture");

        d2h_ev = reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(d2h_event_ptr));
        lane_dst = tokens_d2h_pin.data_ptr<std::int32_t>() + lane * tokens_d2h_pin.size(1);
    } else {
        TORCH_CHECK(static_cast<std::int64_t>(host_tokens.size()) == width,
                    "engram_record272_submit_b1_async: host_tokens len mismatch");
    }

    // Retire the prior background lookup before touching any shared input lane
    // or output slab so no concurrent CPU reader/writer can race on either buffer.
    if (prev_job_id > 0) {
        std::unique_lock<std::mutex> lk(store->async_mu);
        TORCH_CHECK(prev_job_id < store->next_job_id,
                    "engram_record272_submit_b1_async: unknown prev_job_id ", prev_job_id);
        store->async_done_cv.wait(lk, [&]() {
            return store->completed_job_id.load(std::memory_order_acquire) >= prev_job_id;
        });
        auto& errors = store->async_errors;
        if (!errors.empty() && errors.front().first <= prev_job_id) {
            std::string msg = std::move(errors.front().second);
            errors.pop_front();
            TORCH_CHECK(false, msg);
        }
    }
    if (reads_done_event_ptr != 0) {
        cudaEvent_t rd_ev =
            reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(reads_done_event_ptr));
        cudaError_t rq = cudaEventQuery(rd_ev);
        if (rq == cudaErrorNotReady) {
            rq = cudaEventSynchronize(rd_ev);
        }
        TORCH_CHECK(rq == cudaSuccess,
                    "engram_record272_submit_b1_async: reads_done event error: ",
                    cudaGetErrorString(rq));
    }

    AsyncJob job;
    store->acquire_inputs(job);
    job.rows = out_rows;
    job.flags = ready_flags;
    job.mask = out_mask.value_or(at::Tensor{});

    job.query_starts.resize(2);
    job.query_starts[0] = 0;
    job.query_starts[1] = width;

    job.positions.resize(static_cast<std::size_t>(width));
    for (std::int64_t k = 0; k < width; ++k) {
        job.positions[static_cast<std::size_t>(k)] = pos0 + k;
    }

    job.lookback_tokens.resize(lookback_tokens.size());
    for (std::size_t i = 0; i < lookback_tokens.size(); ++i) {
        job.lookback_tokens[i] = lookback_tokens[i];
    }

    struct SubmitCleanupGuard {
        bool committed = false;
        bool dma_submitted = false;
        bool d2h_ev_recorded = false;
        bool header_written = false;
        int gpu_dev = -1;
        cudaStream_t stream = nullptr;
        cudaEvent_t d2h_ev = nullptr;
        std::int32_t* seq_ptr = nullptr;
        std::int32_t* act_ptr = nullptr;
        std::int32_t prev_seq = 0;
        std::int32_t prev_act = 0;

        ~SubmitCleanupGuard() noexcept {
            if (committed) {
                return;
            }
            if (header_written) {
                *seq_ptr = prev_seq;
                *act_ptr = prev_act;
            }
            if (dma_submitted || d2h_ev_recorded) {
                const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(gpu_dev));
                if (d2h_ev_recorded && d2h_ev != nullptr) {
                    (void)cudaEventSynchronize(d2h_ev);
                } else if (dma_submitted) {
                    (void)cudaStreamSynchronize(stream);
                }
                (void)cudaGetLastError();
            }
        }
    } cleanup;

    if (use_gpu_draft) {
        const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(gpu_dev));
        const at::cuda::CUDAStream cuda_stream =
            at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(gpu_dev));
        cudaStream_t stream = cuda_stream.stream();
        cleanup.gpu_dev = gpu_dev;
        cleanup.stream = stream;
        cleanup.d2h_ev = d2h_ev;

        cudaError_t qerr = cudaEventQuery(d2h_ev);
        if (qerr == cudaErrorNotReady) {
            qerr = cudaEventSynchronize(d2h_ev);
        }
        TORCH_CHECK(qerr == cudaSuccess,
                    "engram_record272_submit_b1_async: d2h event error: ",
                    cudaGetErrorString(qerr));

        lane_dst[0] = static_cast<std::int32_t>(anchor_token);
        if (width > 1) {
            const std::int32_t* src_row =
                draft_tokens_ws->data_ptr<std::int32_t>() + draft_slot * draft_tokens_ws->stride(0);
            const std::size_t nbytes = static_cast<std::size_t>(width - 1) * sizeof(std::int32_t);
            const cudaError_t cerr =
                cudaMemcpyAsync(lane_dst + 1, src_row, nbytes, cudaMemcpyDeviceToHost, stream);
            TORCH_CHECK(cerr == cudaSuccess,
                        "engram_record272_submit_b1_async: cudaMemcpyAsync failed: ",
                        cudaGetErrorString(cerr));
            cleanup.dma_submitted = true;
            if (auto* host_alloc = at::getHostAllocator(at::kCUDA)) {
                host_alloc->record_event(
                    tokens_d2h_pin.storage().data_ptr().get(),
                    tokens_d2h_pin.storage().data_ptr().get_context(),
                    cuda_stream.unwrap());
            }
        }
        const cudaError_t rerr = cudaEventRecord(d2h_ev, stream);
        TORCH_CHECK(rerr == cudaSuccess,
                    "engram_record272_submit_b1_async: cudaEventRecord failed: ",
                    cudaGetErrorString(rerr));
        cleanup.d2h_ev_recorded = true;

        job.source = tokens_d2h_pin;
        job.tokens_pin_ptr = lane_dst;
        job.num_tokens = width;
        job.tokens_pin_kind = IntViewKind::I32;
        job.cuda_d2h_event = d2h_ev;
    } else {
        job.tokens_copy.resize(static_cast<std::size_t>(width));
        for (std::int64_t k = 0; k < width; ++k) {
            job.tokens_copy[static_cast<std::size_t>(k)] = host_tokens[static_cast<std::size_t>(k)];
        }
        job.num_tokens = width;
        job.cuda_d2h_event = nullptr;
    }

    job.out_rows_ptr = out_rows.data_ptr<std::uint8_t>();
    job.out_rows_cap_tokens = out_rows.size(1);
    job.out_mask_ptr = mask_ptr;
    job.out_mask_cap = mask_cap;
    job.ready_flags_ptr = static_cast<std::uint32_t*>(ready_flags.data_ptr());
    job.ready_flags_len = ready_flags.numel();
    job.target_seq = static_cast<std::uint32_t>(target_seq) & kEngramReadyFlagSeqMask;

    auto* seq_ptr = target_seq_pin.data_ptr<std::int32_t>();
    auto* act_ptr = num_active_pin.data_ptr<std::int32_t>();
    cleanup.seq_ptr = seq_ptr;
    cleanup.act_ptr = act_ptr;
    cleanup.prev_seq = *seq_ptr;
    cleanup.prev_act = *act_ptr;
    *seq_ptr = static_cast<std::int32_t>(target_seq);
    *act_ptr = static_cast<std::int32_t>(n_active);
    cleanup.header_written = true;

    const std::int64_t job_id = store->enqueue(std::move(job));
    cleanup.committed = true;
    return job_id;
}

void engram_record272_wait_async(std::int64_t handle, std::int64_t job_id) {
    auto store = get_store(handle);
    std::unique_lock<std::mutex> lk(store->async_mu);
    const auto target = job_id > 0 ? job_id : store->next_job_id - 1;
    TORCH_CHECK(target < store->next_job_id, "engram_record272: unknown job ", target);
    store->async_done_cv.wait(lk, [&]() {
        return store->completed_job_id.load(std::memory_order_acquire) >= target;
    });
    auto& errors = store->async_errors;
    if (!errors.empty() && errors.front().first <= target) {
        std::string msg = std::move(errors.front().second);
        errors.pop_front();
        TORCH_CHECK(false, msg);
    }
}

std::int64_t engram_record272_submit_fused_handoff(
    std::int64_t handle,
    const at::Tensor& handoff_slab_pin,
    const at::Tensor& out_rows,
    const c10::optional<at::Tensor>& out_mask,
    const at::Tensor& ready_flags,
    std::int64_t target_seq,
    std::int64_t num_slots,
    const c10::optional<at::Tensor>& abort_flag,
    std::int64_t timeout_ms) {
    auto store = get_store(handle);

    TORCH_CHECK(target_seq > 0 && target_seq <= 0x7FFFFFFFLL,
                "engram_record272_submit_fused_handoff: target_seq must be in [1, 2^31-1]");
    TORCH_CHECK(num_slots >= 1 && num_slots <= INT32_MAX,
                "engram_record272_submit_fused_handoff: invalid num_slots");
    TORCH_CHECK(store->lookback_depth <= kFusedEngramLookbackDepth,
                "engram_record272_submit_fused_handoff: unsupported lookback depth");
    TORCH_CHECK(handoff_slab_pin.device().is_cpu() && handoff_slab_pin.is_contiguous() &&
                    handoff_slab_pin.scalar_type() == at::kByte &&
                    handoff_slab_pin.numel() >= num_slots * kFusedEngramSlotBytes,
                "engram_record272_submit_fused_handoff: handoff_slab_pin must be contiguous CPU uint8 "
                "of >= num_slots * ", kFusedEngramSlotBytes, " bytes");
    const auto* slab_base = handoff_slab_pin.data_ptr<std::uint8_t>();
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(slab_base) & 63u) == 0u,
                "engram_record272_submit_fused_handoff: handoff_slab_pin must be 64-byte aligned");

    TORCH_CHECK(out_rows.device().is_cpu() && out_rows.is_contiguous() &&
                    out_rows.scalar_type() == at::kByte && out_rows.dim() == 4 &&
                    out_rows.size(0) >= store->num_layers &&
                    out_rows.size(2) == store->n_hash_cols &&
                    out_rows.size(3) == static_cast<std::int64_t>(kPackedBytes),
                "engram_record272_submit_fused_handoff: invalid out_rows");
    TORCH_CHECK(ready_flags.device().is_cpu() && ready_flags.is_contiguous() &&
                    (ready_flags.scalar_type() == at::kInt ||
                     ready_flags.scalar_type() == at::kUInt32) &&
                    ready_flags.numel() >= store->num_layers,
                "engram_record272_submit_fused_handoff: ready_flags must be contiguous CPU int32/uint32 [>=L]");
    if (ready_flags.numel() > 0) {
        TORCH_CHECK(
            (reinterpret_cast<std::uintptr_t>(ready_flags.data_ptr()) & (alignof(std::uint32_t) - 1u)) == 0u,
            "engram_record272_submit_fused_handoff: ready_flags pointer must be 4-byte aligned");
    }

    const std::int32_t* abort_ptr = nullptr;
    if (abort_flag.has_value() && abort_flag->defined()) {
        TORCH_CHECK(abort_flag->device().is_cpu() && abort_flag->is_contiguous() &&
                        abort_flag->scalar_type() == at::kInt && abort_flag->numel() >= 1,
                    "engram_record272_submit_fused_handoff: abort_flag must be contiguous CPU int32 [>=1]");
        abort_ptr = abort_flag->data_ptr<std::int32_t>();
        TORCH_CHECK(
            (reinterpret_cast<std::uintptr_t>(abort_ptr) & (alignof(std::int32_t) - 1u)) == 0u,
            "engram_record272_submit_fused_handoff: abort_flag pointer must be 4-byte aligned");
    }

    std::int64_t eff_timeout_ms = timeout_ms;
    if (eff_timeout_ms <= 0) {
        const char* env_t = std::getenv("KEEL_DEEPSEEK_V41_FUSED_ENGRAM_TIMEOUT_MS");
        if (env_t && env_t[0]) {
            eff_timeout_ms = std::strtoll(env_t, nullptr, 10);
        }
        if (eff_timeout_ms <= 0) {
            eff_timeout_ms = 30000;
        }
    }

    const std::uint32_t u_seq = static_cast<std::uint32_t>(target_seq);
    const std::uint32_t slot_idx = u_seq % static_cast<std::uint32_t>(num_slots);

    AsyncJob job;
    job.source = handoff_slab_pin;
    job.rows = out_rows;
    job.flags = ready_flags;
    job.mask = out_mask.value_or(at::Tensor{});
    job.abort_flag = abort_flag.value_or(at::Tensor{});
    job.is_fused_handoff = true;
    job.handoff_slot_ptr =
        reinterpret_cast<const FusedEngramHandoff*>(slab_base) + slot_idx;
    job.abort_flag_ptr = abort_ptr;
    job.timeout_ms = eff_timeout_ms;
    job.out_rows_ptr = out_rows.data_ptr<std::uint8_t>();
    job.out_rows_cap_tokens = out_rows.size(1);
    if (out_mask.has_value() && out_mask->defined()) {
        TORCH_CHECK(out_mask->device().is_cpu() && out_mask->is_contiguous() &&
                        (out_mask->scalar_type() == at::kBool || out_mask->scalar_type() == at::kByte),
                    "engram_record272_submit_fused_handoff: invalid out_mask");
        job.out_mask_ptr = static_cast<std::uint8_t*>(out_mask->data_ptr());
        job.out_mask_cap = out_mask->numel();
    }
    job.ready_flags_ptr = static_cast<std::uint32_t*>(ready_flags.data_ptr());
    job.ready_flags_len = ready_flags.numel();
    job.target_seq = u_seq;

    return store->enqueue(std::move(job));
}

std::int64_t engram_record272_abort_fused(std::int64_t handle) {
    auto store = get_store(handle);
    const std::uint64_t epoch = store->fused_abort_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    store->async_cv.notify_all();
    return static_cast<std::int64_t>(epoch);
}

}  // namespace keel_deepseek_v41
