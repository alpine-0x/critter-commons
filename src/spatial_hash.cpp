#include "cc/spatial_hash.hpp"
#include "cc/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace cc {

void SpatialHashGrid::init(
    float world_width,
    float world_height,
    float desired_cell_size,
    Topology topology,
    uint32_t max_entities
) {
    world_width_ = (std::isfinite(world_width) && world_width > 1e-3f) ? world_width : 1e-3f;
    world_height_ = (std::isfinite(world_height) && world_height > 1e-3f) ? world_height : 1e-3f;
    const float safe_cell = (std::isfinite(desired_cell_size) && desired_cell_size > 1e-3f) ? desired_cell_size : 1e-3f;
    topology_ = topology;
    max_entities_ = max_entities;

    const double raw_cols = std::ceil(static_cast<double>(world_width_) / static_cast<double>(safe_cell));
    const double raw_rows = std::ceil(static_cast<double>(world_height_) / static_cast<double>(safe_cell));
    cols_ = static_cast<int>(std::clamp(raw_cols, 1.0, 4096.0));
    rows_ = static_cast<int>(std::clamp(raw_rows, 1.0, 4096.0));

    cell_w_ = world_width_ / static_cast<float>(cols_);
    cell_h_ = world_height_ / static_cast<float>(rows_);

    const uint32_t num_cells = static_cast<uint32_t>(cols_) * static_cast<uint32_t>(rows_);
    cell_counts_.assign(num_cells, 0U);
    cell_offsets_.assign(num_cells + 1U, 0U);
    entity_cell_.assign(max_entities_, 0U);
    entity_slot_in_cell_.assign(max_entities_, 0U);
    sorted_indices_.assign(max_entities_, 0U);
    active_cells_.assign(std::min(max_entities_, num_cells) + 1U, 0U);
    worker_max_radii_.assign(128U, 0.0f);

    indexed_count_ = 0;
    active_cell_count_ = 0;
    max_entity_radius_ = 0.0f;
}

uint32_t SpatialHashGrid::cell_index_for(float px, float py) const noexcept {
    const float nx = apply_topology_coord(px, world_width_, topology_);
    const float ny = apply_topology_coord(py, world_height_, topology_);

    const double gx = (static_cast<double>(nx) * static_cast<double>(cols_)) / static_cast<double>(world_width_);
    const double gy = (static_cast<double>(ny) * static_cast<double>(rows_)) / static_cast<double>(world_height_);
    const int cx = std::clamp(static_cast<int>(std::floor(gx)), 0, cols_ - 1);
    const int cy = std::clamp(static_cast<int>(std::floor(gy)), 0, rows_ - 1);
    return static_cast<uint32_t>(cy) * static_cast<uint32_t>(cols_) + static_cast<uint32_t>(cx);
}

void SpatialHashGrid::rebuild(
    const float* xs,
    const float* ys,
    const float* radii,
    uint32_t count,
    ThreadPool* pool,
    bool deterministic_order
) noexcept {
    const uint32_t num_cells = static_cast<uint32_t>(cols_) * static_cast<uint32_t>(rows_);
    indexed_count_ = (xs != nullptr && ys != nullptr) ? std::min(count, max_entities_) : 0U;
    max_entity_radius_ = 0.0f;

    // Sparse reset: clear only previously non-empty cells in O(prev_active) instead of O(num_cells).
    if (pool != nullptr && pool->thread_count() > 1U && active_cell_count_ >= 4096U) {
        pool->parallel_for(0, active_cell_count_, 1024U, [&](size_t beg, size_t end) {
            for (size_t k = beg; k < end; ++k) {
                cell_counts_[active_cells_[k]] = 0U;
            }
        });
    } else {
        for (uint32_t k = 0; k < active_cell_count_; ++k) {
            cell_counts_[active_cells_[k]] = 0U;
        }
    }
    active_cell_count_ = 0U;

    if (indexed_count_ == 0U || num_cells == 0U) {
        return;
    }

    if (pool != nullptr && pool->thread_count() > 1U && indexed_count_ >= 1024U) {
        const uint32_t n_threads = std::min<uint32_t>(
            pool->thread_count(),
            static_cast<uint32_t>(worker_max_radii_.size())
        );
        for (uint32_t t = 0; t < n_threads; ++t) {
            worker_max_radii_[t] = 0.0f;
        }

        std::atomic<uint32_t> active_cnt{0U};

        // Pass 1: Parallel cell assignment, atomic intra-cell slot claim, and sparse active-cell discovery.
        pool->parallel_for_indexed(0, indexed_count_, 512U, [&](uint32_t slot_idx, size_t beg, size_t end) {
            float local_max_r = 0.0f;
            for (size_t iu = beg; iu < end; ++iu) {
                const uint32_t i = static_cast<uint32_t>(iu);
                const uint32_t c = cell_index_for(xs[i], ys[i]);
                entity_cell_[i] = c;
                const uint32_t pos_in_cell =
                    std::atomic_ref<uint32_t>(cell_counts_[c]).fetch_add(1U, std::memory_order_relaxed);
                entity_slot_in_cell_[i] = pos_in_cell;
                if (pos_in_cell == 0U) {
                    const uint32_t ac = active_cnt.fetch_add(1U, std::memory_order_relaxed);
                    active_cells_[ac] = c;
                }
                if (radii != nullptr && std::isfinite(radii[i]) && radii[i] > local_max_r) {
                    local_max_r = radii[i];
                }
            }
            if (slot_idx < n_threads && local_max_r > worker_max_radii_[slot_idx]) {
                worker_max_radii_[slot_idx] = local_max_r;
            }
        });

        active_cell_count_ = active_cnt.load(std::memory_order_relaxed);
        for (uint32_t t = 0; t < n_threads; ++t) {
            if (worker_max_radii_[t] > max_entity_radius_) {
                max_entity_radius_ = worker_max_radii_[t];
            }
        }

        // Prefix sum exclusively over non-empty cells (<= indexed_count_ entries even on large grids).
        uint32_t running = 0U;
        for (uint32_t k = 0; k < active_cell_count_; ++k) {
            const uint32_t c = active_cells_[k];
            cell_offsets_[c] = running;
            running += cell_counts_[c];
        }

        // Pass 2: Parallel scatter into flat CSR sorted_indices_.
        pool->parallel_for(0, indexed_count_, 512U, [&](size_t beg, size_t end) {
            for (size_t iu = beg; iu < end; ++iu) {
                const uint32_t i = static_cast<uint32_t>(iu);
                const uint32_t c = entity_cell_[i];
                sorted_indices_[cell_offsets_[c] + entity_slot_in_cell_[i]] = i;
            }
        });

        // Optional canonical intra-cell ascending sort for StrictBitwise parity.
        if (deterministic_order) {
            pool->parallel_for(0, active_cell_count_, 256U, [&](size_t beg, size_t end) {
                for (size_t k = beg; k < end; ++k) {
                    const uint32_t c = active_cells_[k];
                    const uint32_t cnt = cell_counts_[c];
                    if (cnt > 1U) {
                        uint32_t* ptr = sorted_indices_.data() + cell_offsets_[c];
                        std::sort(ptr, ptr + cnt);
                    }
                }
            });
        }
        return;
    }

    // Fast sparse serial path for small entity counts or single-threaded mode.
    uint32_t ac = 0U;
    for (uint32_t i = 0; i < indexed_count_; ++i) {
        const uint32_t c = cell_index_for(xs[i], ys[i]);
        entity_cell_[i] = c;
        const uint32_t prev = cell_counts_[c]++;
        entity_slot_in_cell_[i] = prev;
        if (prev == 0U) {
            active_cells_[ac++] = c;
        }
        if (radii != nullptr && std::isfinite(radii[i]) && radii[i] > max_entity_radius_) {
            max_entity_radius_ = radii[i];
        }
    }
    active_cell_count_ = ac;

    uint32_t running = 0U;
    for (uint32_t k = 0; k < active_cell_count_; ++k) {
        const uint32_t c = active_cells_[k];
        cell_offsets_[c] = running;
        running += cell_counts_[c];
    }

    for (uint32_t i = 0; i < indexed_count_; ++i) {
        const uint32_t c = entity_cell_[i];
        sorted_indices_[cell_offsets_[c] + entity_slot_in_cell_[i]] = i;
    }
}

} // namespace cc
