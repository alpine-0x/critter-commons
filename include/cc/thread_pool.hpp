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

// Persistent, zero-allocation spin-then-park fork-join thread pool.
// Supports sub-microsecond intra-tick phase barriers and zero idle CPU when parked.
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
        if (min_grain == 0) {
            min_grain = 1;
        }

        using FnType = std::remove_reference_t<Fn>;
        auto trampoline = [](void* ctx, uint32_t /*slot_idx*/, size_t chunk_begin, size_t chunk_end) {
            (*static_cast<FnType*>(ctx))(chunk_begin, chunk_end);
        };
        dispatch_range(
            begin, end, min_grain, trampoline,
            const_cast<void*>(static_cast<const void*>(std::addressof(fn)))
        );
    }

    // Executes fn(slot_idx, chunk_begin, chunk_end) across [begin, end) where
    // slot_idx is in [0, thread_count()) (0 = calling thread, 1..N-1 = background workers).
    template <typename Fn>
    void parallel_for_indexed(size_t begin, size_t end, size_t min_grain, Fn&& fn) {
        if (begin >= end) {
            return;
        }
        if (min_grain == 0) {
            min_grain = 1;
        }

        using FnType = std::remove_reference_t<Fn>;
        auto trampoline = [](void* ctx, uint32_t slot_idx, size_t chunk_begin, size_t chunk_end) {
            (*static_cast<FnType*>(ctx))(slot_idx, chunk_begin, chunk_end);
        };
        dispatch_range(
            begin, end, min_grain, trampoline,
            const_cast<void*>(static_cast<const void*>(std::addressof(fn)))
        );
    }

private:
    using TaskFn = void (*)(void*, uint32_t, size_t, size_t);

    void dispatch_range(size_t begin, size_t end, size_t min_grain, TaskFn fn, void* ctx);
    void worker_loop(uint32_t worker_index);
    void execute_chunks(TaskFn fn, void* ctx, uint32_t slot_idx, size_t end, size_t chunk_size) noexcept;

    uint32_t total_threads_ = 1;
    std::vector<std::thread> workers_;

    // Read-mostly job descriptor written only by the caller when pending_workers_ == 0
    // before publishing generation_ (release), and read by workers after observing generation_ (acquire).
    alignas(64) TaskFn current_fn_ = nullptr;
    void* current_ctx_ = nullptr;
    size_t current_end_ = 0;
    size_t current_chunk_ = 1;
    uint32_t workers_to_run_ = 0;

    // Hot dynamic chunk counter on its own cache line.
    alignas(64) std::atomic<size_t> next_index_{0};

    // Barrier control atomics isolated on their own cache line.
    alignas(64) std::atomic<uint64_t> generation_{0};
    std::atomic<uint32_t> pending_workers_{0};
    std::atomic<uint32_t> sleeping_workers_{0};
    std::atomic<uint32_t> main_waiting_{0};
    std::atomic<bool> busy_{false};
    std::atomic<bool> stop_{false};

    std::mutex mutex_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;

    std::mutex err_mutex_;
    std::exception_ptr first_exception_{};
};

} // namespace cc
