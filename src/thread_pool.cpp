#include "cc/thread_pool.hpp"

#include <algorithm>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace cc {

namespace {

inline void cpu_relax() noexcept {
#if defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

#if defined(__SANITIZE_THREAD__)
constexpr uint32_t kWorkerSpinIters = 8U;
constexpr uint32_t kMainSpinIters = 8U;
inline void seq_cst_hardware_fence() noexcept {}
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
constexpr uint32_t kWorkerSpinIters = 8U;
constexpr uint32_t kMainSpinIters = 8U;
inline void seq_cst_hardware_fence() noexcept {}
#else
constexpr uint32_t kWorkerSpinIters = 4096U;
constexpr uint32_t kMainSpinIters = 2048U;
inline void seq_cst_hardware_fence() noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
#endif
#else
constexpr uint32_t kWorkerSpinIters = 4096U;
constexpr uint32_t kMainSpinIters = 2048U;
inline void seq_cst_hardware_fence() noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
#endif

} // namespace

ThreadPool::ThreadPool(uint32_t requested_threads) {
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) {
        hw = 1;
    }
    total_threads_ = (requested_threads == 0) ? hw : requested_threads;
    if (total_threads_ < 1) {
        total_threads_ = 1;
    }

    const uint32_t worker_count = total_threads_ - 1;
    workers_.reserve(worker_count);
    for (uint32_t i = 0; i < worker_count; ++i) {
        workers_.emplace_back(&ThreadPool::worker_loop, this, i);
    }
}

ThreadPool::~ThreadPool() {
    stop_.store(true, std::memory_order_seq_cst);
    generation_.fetch_add(1ULL, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lock(mutex_);
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void ThreadPool::dispatch_range(size_t begin, size_t end, size_t min_grain, TaskFn fn, void* ctx) {
    const size_t total = end - begin;
    const size_t target_chunks = static_cast<size_t>(total_threads_) * 8;
    const size_t chunk_size = std::max(min_grain, (total + target_chunks - 1) / target_chunks);
    const size_t num_chunks = (total + chunk_size - 1) / chunk_size;

    if (num_chunks <= 1 || workers_.empty()) {
        fn(ctx, 0U, begin, end);
        return;
    }

    // If nested or concurrent call occurs while pool is already busy, execute inline sequentially.
    bool expected_busy = false;
    if (!busy_.compare_exchange_strong(expected_busy, true, std::memory_order_acq_rel)) {
        fn(ctx, 0U, begin, end);
        return;
    }

    const uint32_t all_workers = static_cast<uint32_t>(workers_.size());
    const uint32_t needed_workers = static_cast<uint32_t>(
        std::min<size_t>(workers_.size(), num_chunks - 1)
    );

    // Safe to write without mutex: all background workers finished previous generation
    // before pending_workers_ reached 0 and busy_ was released.
    current_fn_ = fn;
    current_ctx_ = ctx;
    current_end_ = end;
    current_chunk_ = chunk_size;
    workers_to_run_ = needed_workers;
    first_exception_ = nullptr;
    next_index_.store(begin, std::memory_order_relaxed);
    pending_workers_.store(all_workers, std::memory_order_relaxed);

    // Publish new generation (Dekker seq_cst pair with sleeping_workers_ + hardware DMB fence on ARMv8).
    generation_.fetch_add(1ULL, std::memory_order_seq_cst);
    seq_cst_hardware_fence();
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0U) {
        std::lock_guard<std::mutex> lock(mutex_);
        cv_start_.notify_all();
    }

    // Main thread participates as slot 0.
    execute_chunks(fn, ctx, 0U, end, chunk_size);

    // Fast user-space spin wait for remaining workers, falling back to condvar if delayed.
    uint32_t spins = 0;
    while (pending_workers_.load(std::memory_order_acquire) != 0U) {
        if (spins < kMainSpinIters) {
            cpu_relax();
            ++spins;
        } else {
            std::unique_lock<std::mutex> lock(mutex_);
            main_waiting_.store(1U, std::memory_order_seq_cst);
            seq_cst_hardware_fence();
            cv_done_.wait(lock, [this]() {
                return pending_workers_.load(std::memory_order_seq_cst) == 0U;
            });
            main_waiting_.store(0U, std::memory_order_seq_cst);
            break;
        }
    }

    std::exception_ptr rethrow_exc = first_exception_;
    first_exception_ = nullptr;
    busy_.store(false, std::memory_order_release);

    if (rethrow_exc) {
        std::rethrow_exception(rethrow_exc);
    }
}

void ThreadPool::worker_loop(uint32_t worker_index) {
    const uint32_t slot_idx = worker_index + 1U;
    uint64_t seen_gen = 0;

    while (true) {
        uint64_t gen = generation_.load(std::memory_order_acquire);
        if (gen == seen_gen) {
            uint32_t spins = 0;
            while (spins < kWorkerSpinIters) {
                cpu_relax();
                ++spins;
                if (stop_.load(std::memory_order_relaxed)) {
                    return;
                }
                gen = generation_.load(std::memory_order_acquire);
                if (gen != seen_gen) {
                    break;
                }
            }

            if (gen == seen_gen) {
                std::unique_lock<std::mutex> lock(mutex_);
                sleeping_workers_.fetch_add(1U, std::memory_order_seq_cst);
                seq_cst_hardware_fence();
                cv_start_.wait(lock, [this, seen_gen]() {
                    return stop_.load(std::memory_order_seq_cst) ||
                           generation_.load(std::memory_order_seq_cst) != seen_gen;
                });
                sleeping_workers_.fetch_sub(1U, std::memory_order_seq_cst);
                if (stop_.load(std::memory_order_acquire)) {
                    return;
                }
                gen = generation_.load(std::memory_order_acquire);
            }
        }

        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        seen_gen = gen;

        if (worker_index < workers_to_run_) {
            execute_chunks(current_fn_, current_ctx_, slot_idx, current_end_, current_chunk_);
        }

        // Complete barrier participation (Dekker seq_cst pair with main_waiting_ + hardware DMB fence on ARMv8).
        if (pending_workers_.fetch_sub(1U, std::memory_order_seq_cst) == 1U) {
            seq_cst_hardware_fence();
            if (main_waiting_.load(std::memory_order_seq_cst) != 0U) {
                std::lock_guard<std::mutex> lock(mutex_);
                cv_done_.notify_one();
            }
        }
    }
}

void ThreadPool::execute_chunks(
    TaskFn fn,
    void* ctx,
    uint32_t slot_idx,
    size_t end,
    size_t chunk_size
) noexcept {
    while (true) {
        const size_t start = next_index_.fetch_add(chunk_size, std::memory_order_relaxed);
        if (start >= end) {
            break;
        }
        const size_t stop = std::min(start + chunk_size, end);
        try {
            fn(ctx, slot_idx, start, stop);
        } catch (...) {
            std::lock_guard<std::mutex> lock(err_mutex_);
            if (!first_exception_) {
                first_exception_ = std::current_exception();
            }
            next_index_.store(end, std::memory_order_relaxed);
            break;
        }
    }
}

} // namespace cc
