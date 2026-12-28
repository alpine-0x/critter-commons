#include "cc/thread_pool.hpp"

#include <algorithm>

namespace cc {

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
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        ++generation_;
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
    // Choose chunk size for good load balancing while respecting min_grain.
    const size_t target_chunks = static_cast<size_t>(total_threads_) * 4;
    const size_t chunk_size = std::max(min_grain, (total + target_chunks - 1) / target_chunks);
    const size_t num_chunks = (total + chunk_size - 1) / chunk_size;

    if (num_chunks <= 1) {
        fn(ctx, begin, end);
        return;
    }

    const uint32_t needed_workers = static_cast<uint32_t>(
        std::min<size_t>(workers_.size(), num_chunks - 1)
    );

    bool already_busy = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // If nested call occurs while pool is already busy, run sequentially inline.
        if (busy_) {
            already_busy = true;
        } else {
            busy_ = true;
            current_fn_ = fn;
            current_ctx_ = ctx;
            current_end_ = end;
            current_chunk_ = chunk_size;
            next_index_.store(begin, std::memory_order_relaxed);
            first_exception_ = nullptr;
            workers_to_wake_ = needed_workers;
            active_workers_ = needed_workers;
            ++generation_;
        }
    }
    if (already_busy) {
        fn(ctx, begin, end);
        return;
    }

    cv_start_.notify_all();

    // Main thread participates in work execution.
    execute_chunks(fn, ctx, end, chunk_size);

    std::exception_ptr rethrow_exc;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_done_.wait(lock, [this]() { return active_workers_ == 0; });
        busy_ = false;
        rethrow_exc = first_exception_;
        first_exception_ = nullptr;
    }

    if (rethrow_exc) {
        std::rethrow_exception(rethrow_exc);
    }
}

void ThreadPool::worker_loop(uint32_t worker_index) {
    uint64_t seen_gen = 0;

    while (true) {
        TaskFn fn = nullptr;
        void* ctx = nullptr;
        size_t end = 0;
        size_t chunk_size = 1;
        bool should_run = false;

        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_start_.wait(lock, [this, seen_gen]() {
                return stop_ || generation_ != seen_gen;
            });
            if (stop_) {
                return;
            }
            seen_gen = generation_;
            if (worker_index < workers_to_wake_) {
                fn = current_fn_;
                ctx = current_ctx_;
                end = current_end_;
                chunk_size = current_chunk_;
                should_run = true;
            }
        }

        if (should_run) {
            execute_chunks(fn, ctx, end, chunk_size);

            std::lock_guard<std::mutex> lock(mutex_);
            if (--active_workers_ == 0) {
                cv_done_.notify_one();
            }
        }
    }
}

void ThreadPool::execute_chunks(TaskFn fn, void* ctx, size_t end, size_t chunk_size) noexcept {
    while (true) {
        const size_t start = next_index_.fetch_add(chunk_size, std::memory_order_relaxed);
        if (start >= end) {
            break;
        }
        const size_t stop = std::min(start + chunk_size, end);
        try {
            fn(ctx, start, stop);
        } catch (...) {
            std::lock_guard<std::mutex> lock(err_mutex_);
            if (!first_exception_) {
                first_exception_ = std::current_exception();
            }
            // Drain remaining indices so all threads exit cleanly.
            next_index_.store(end, std::memory_order_relaxed);
            break;
        }
    }
}

} // namespace cc
