#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace cc {

// Persistent, zero-allocation fork-join thread pool for deterministic parallel loops.
class ThreadPool {
public:
    explicit ThreadPool(uint32_t requested_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    [[nodiscard]] uint32_t thread_count() const noexcept { return total_threads_; }

    // Executes fn(chunk_begin, chunk_end) across [begin, end) with zero heap allocation.
    // Calling thread participates in execution. Nested calls execute inline sequentially.
    template <typename Fn>
    void parallel_for(size_t begin, size_t end, size_t min_grain, Fn&& fn) {
        if (begin >= end) {
            return;
        }
        const size_t total = end - begin;
        if (min_grain == 0) {
            min_grain = 1;
        }
        if (total_threads_ <= 1 || total <= min_grain) {
            fn(begin, end);
            return;
        }

        using FnType = std::remove_reference_t<Fn>;
        auto trampoline = [](void* ctx, size_t chunk_begin, size_t chunk_end) {
            (*static_cast<FnType*>(ctx))(chunk_begin, chunk_end);
        };
        dispatch_range(
            begin, end, min_grain, trampoline,
            const_cast<void*>(static_cast<const void*>(std::addressof(fn)))
        );
    }

private:
    using TaskFn = void (*)(void*, size_t, size_t);

    void dispatch_range(size_t begin, size_t end, size_t min_grain, TaskFn fn, void* ctx);
    void worker_loop(uint32_t worker_index);
    void execute_chunks(TaskFn fn, void* ctx, size_t end, size_t chunk_size) noexcept;

    uint32_t total_threads_ = 1;
    std::vector<std::thread> workers_;

    std::mutex mutex_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;

    // Synchronized via mutex_ around generation_ transitions.
    bool stop_ = false;
    bool busy_ = false;
    uint64_t generation_ = 0;
    uint32_t active_workers_ = 0;
    uint32_t workers_to_wake_ = 0;

    TaskFn current_fn_ = nullptr;
    void* current_ctx_ = nullptr;
    size_t current_end_ = 0;
    size_t current_chunk_ = 1;
    std::atomic<size_t> next_index_{0};

    std::mutex err_mutex_;
    std::exception_ptr first_exception_{};
};

} // namespace cc
