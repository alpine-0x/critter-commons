#pragma once

#include "cc/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cc {

class ThreadPool;

// Zero-allocation flat CSR (Compressed Sparse Row) spatial hash grid with sparse active-cell
// tracking (O(active_entities) rebuild independent of grid resolution) and parallel rebuild support.
// Supports both Toroidal (wrap-around) and Bounded topologies without duplicate cell visits.
class SpatialHashGrid {
public:
    SpatialHashGrid() = default;

    void init(
        float world_width,
        float world_height,
        float desired_cell_size,
        Topology topology,
        uint32_t max_entities
    );

    // Rebuilds spatial index from dense SoA positions/radii. Zero heap allocations.
    // When `pool != nullptr` and `count >= 1024`, executes in parallel across worker threads.
    // When `deterministic_order == true`, intra-cell entity indices are sorted ascending.
    void rebuild(
        const float* xs,
        const float* ys,
        const float* radii,
        uint32_t count,
        ThreadPool* pool = nullptr,
        bool deterministic_order = true
    ) noexcept;

    [[nodiscard]] int cols() const noexcept { return cols_; }
    [[nodiscard]] int rows() const noexcept { return rows_; }
    [[nodiscard]] uint32_t cell_count() const noexcept { return static_cast<uint32_t>(cols_ * rows_); }
    [[nodiscard]] float cell_width() const noexcept { return cell_w_; }
    [[nodiscard]] float cell_height() const noexcept { return cell_h_; }
    [[nodiscard]] float max_entity_radius() const noexcept { return max_entity_radius_; }
    [[nodiscard]] uint32_t indexed_count() const noexcept { return indexed_count_; }

    // Invokes cb(uint32_t dense_idx) for every candidate entity in cells overlapping the query circle.
    // Every overlapping cell is visited at most once, skipping empty cells in O(1).
    template <typename Callback>
    void query_candidates(
        float qx,
        float qy,
        float query_radius,
        bool include_entity_radius,
        Callback&& cb
    ) const {
        if (indexed_count_ == 0 || cols_ <= 0 || rows_ <= 0 ||
            !std::isfinite(qx) || !std::isfinite(qy) || std::isnan(query_radius)) {
            return;
        }
        const float safe_q_f = query_radius > 0.0f ? query_radius : 0.0f;
        const float f_sum = safe_q_f + (include_entity_radius ? max_entity_radius_ : 0.0f);
        const double d_sum = static_cast<double>(safe_q_f) +
                             (include_entity_radius ? static_cast<double>(max_entity_radius_) : 0.0);
        const double eff_r = std::max(d_sum, static_cast<double>(f_sum));

        int min_cx = 0;
        int max_cx = 0;
        int min_cy = 0;
        int max_cy = 0;
        bool full_x = false;
        bool full_y = false;
        if (!compute_cell_window(qx, qy, eff_r, min_cx, max_cx, min_cy, max_cy, full_x, full_y)) {
            return;
        }

        for (int cy = min_cy; cy <= max_cy; ++cy) {
            const int wy = (topology_ == Topology::Toroidal && !full_y) ? wrap_grid_index(cy, rows_) : cy;
            const uint32_t row_offset = static_cast<uint32_t>(wy) * static_cast<uint32_t>(cols_);
            for (int cx = min_cx; cx <= max_cx; ++cx) {
                const int wx = (topology_ == Topology::Toroidal && !full_x) ? wrap_grid_index(cx, cols_) : cx;
                const uint32_t cell = row_offset + static_cast<uint32_t>(wx);
                const uint32_t cnt = cell_counts_[cell];
                if (cnt == 0U) {
                    continue;
                }
                const uint32_t begin = cell_offsets_[cell];
                const uint32_t end = begin + cnt;
                for (uint32_t k = begin; k < end; ++k) {
                    cb(sorted_indices_[k]);
                }
            }
        }
    }

    // Exact circle query with topology-aware shortest delta filtering.
    // Invokes cb(uint32_t dense_idx, float dx, float dy, float dist_sq) for each hit.
    template <typename Callback>
    void query_circle(
        float qx,
        float qy,
        float query_radius,
        const float* xs,
        const float* ys,
        const float* radii,
        bool include_entity_radius,
        Callback&& cb
    ) const {
        if (xs == nullptr || ys == nullptr || std::isnan(query_radius)) {
            return;
        }
        const float safe_q_radius = query_radius > 0.0f ? query_radius : 0.0f;
        query_candidates(qx, qy, safe_q_radius, include_entity_radius, [&](uint32_t idx) {
            const float dx = shortest_delta(qx, xs[idx], world_width_, topology_);
            const float dy = shortest_delta(qy, ys[idx], world_height_, topology_);
            const float dist_sq = dx * dx + dy * dy;
            const float r_sum = safe_q_radius + (include_entity_radius && radii != nullptr ? radii[idx] : 0.0f);
            if (dist_sq <= r_sum * r_sum) {
                cb(idx, dx, dy, dist_sq);
            }
        });
    }

    // Tight 60 Hz narrowphase collision broadphase for unordered pairs (j > self_idx).
    // Scans only `self_radius + max_entity_radius_` (~2x2..3x3 cells) and filters by exact 2D bounding overlap.
    template <typename Callback>
    void query_narrow_contacts(
        uint32_t self_idx,
        float qx,
        float qy,
        float self_radius,
        const float* xs,
        const float* ys,
        const float* radii,
        Callback&& cb
    ) const {
        if (indexed_count_ == 0 || xs == nullptr || ys == nullptr || radii == nullptr ||
            cols_ <= 0 || rows_ <= 0 || !std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(self_radius)) {
            return;
        }
        const float safe_r = self_radius > 0.0f ? self_radius : 0.0f;
        const double eff_r = std::max(
            static_cast<double>(safe_r) + static_cast<double>(max_entity_radius_),
            static_cast<double>(safe_r + max_entity_radius_)
        );

        int min_cx = 0;
        int max_cx = 0;
        int min_cy = 0;
        int max_cy = 0;
        bool full_x = false;
        bool full_y = false;
        if (!compute_cell_window(qx, qy, eff_r, min_cx, max_cx, min_cy, max_cy, full_x, full_y)) {
            return;
        }

        for (int cy = min_cy; cy <= max_cy; ++cy) {
            const int wy = (topology_ == Topology::Toroidal && !full_y) ? wrap_grid_index(cy, rows_) : cy;
            const uint32_t row_offset = static_cast<uint32_t>(wy) * static_cast<uint32_t>(cols_);
            for (int cx = min_cx; cx <= max_cx; ++cx) {
                const int wx = (topology_ == Topology::Toroidal && !full_x) ? wrap_grid_index(cx, cols_) : cx;
                const uint32_t cell = row_offset + static_cast<uint32_t>(wx);
                const uint32_t cnt = cell_counts_[cell];
                if (cnt == 0U) {
                    continue;
                }
                const uint32_t begin = cell_offsets_[cell];
                const uint32_t end = begin + cnt;
                for (uint32_t k = begin; k < end; ++k) {
                    const uint32_t j = sorted_indices_[k];
                    if (j <= self_idx) {
                        continue;
                    }
                    const float dx = shortest_delta(qx, xs[j], world_width_, topology_);
                    const float dy = shortest_delta(qy, ys[j], world_height_, topology_);
                    const float dist_sq = dx * dx + dy * dy;
                    const float r_sum = safe_r + radii[j];
                    if (dist_sq < r_sum * r_sum) {
                        cb(j, dx, dy, dist_sq);
                    }
                }
            }
        }
    }

    // 2D projected ray-corridor broadphase query in a fixed wrap-shifted coordinate frame:
    // invokes cb(uint32_t dense_idx) at most once per entity in cells overlapping the 2D half-line
    // (rox + t * dx, roy + t * dy), t >= 0, expanded by (pad_radius + max(max_entity_radius_, 2.5f)).
    template <typename Callback>
    void query_ray_2d(
        float rox,
        float roy,
        float dx,
        float dy,
        float pad_radius,
        Callback&& cb
    ) const {
        if (indexed_count_ == 0U || cols_ <= 0 || rows_ <= 0) {
            return;
        }
        const float r_pad = std::max(0.0f, pad_radius) + std::max(max_entity_radius_, 2.5f);
        const float inv_cw = 1.0f / std::max(cell_w_, 1e-6f);

        for (int cy = 0; cy < rows_; ++cy) {
            const float y0 = static_cast<float>(cy) * cell_h_ - r_pad;
            const float y1 = static_cast<float>(cy + 1) * cell_h_ + r_pad;
            float min_x = 0.0f;
            float max_x = 0.0f;

            if (std::abs(dy) > 1e-6f) {
                const float inv_dy = 1.0f / dy;
                const float ta = (y0 - roy) * inv_dy;
                const float tb = (y1 - roy) * inv_dy;
                const float t1 = std::max(ta, tb);
                if (t1 < 0.0f) {
                    continue;
                }
                const float t0 = std::max(0.0f, std::min(ta, tb));
                const float xa = rox + t0 * dx;
                const float xb = rox + t1 * dx;
                min_x = std::min(xa, xb) - r_pad;
                max_x = std::max(xa, xb) + r_pad;
            } else {
                if (roy < y0 || roy > y1) {
                    continue;
                }
                if (dx > 1e-6f) {
                    min_x = rox - r_pad;
                    max_x = world_width_ + r_pad;
                } else if (dx < -1e-6f) {
                    min_x = -r_pad;
                    max_x = rox + r_pad;
                } else {
                    min_x = rox - r_pad;
                    max_x = rox + r_pad;
                }
            }

            if (max_x < 0.0f || min_x > world_width_) {
                continue;
            }
            const int cx0 = std::clamp(static_cast<int>(std::floor(min_x * inv_cw)), 0, cols_ - 1);
            const int cx1 = std::clamp(static_cast<int>(std::floor(max_x * inv_cw)), 0, cols_ - 1);
            const uint32_t row_off = static_cast<uint32_t>(cy) * static_cast<uint32_t>(cols_);
            for (int cx = cx0; cx <= cx1; ++cx) {
                const uint32_t cell = row_off + static_cast<uint32_t>(cx);
                const uint32_t cnt = cell_counts_[cell];
                if (cnt == 0U) {
                    continue;
                }
                const uint32_t begin = cell_offsets_[cell];
                const uint32_t end = begin + cnt;
                for (uint32_t k = begin; k < end; ++k) {
                    cb(sorted_indices_[k]);
                }
            }
        }
    }

private:
    [[nodiscard]] uint32_t cell_index_for(float px, float py) const noexcept;
    [[nodiscard]] bool compute_cell_window(
        float qx,
        float qy,
        double eff_r,
        int& min_cx,
        int& max_cx,
        int& min_cy,
        int& max_cy,
        bool& full_x,
        bool& full_y
    ) const noexcept {
        const double cols_d = static_cast<double>(cols_);
        const double rows_d = static_cast<double>(rows_);
        const double w_d = static_cast<double>(world_width_);
        const double h_d = static_cast<double>(world_height_);
        full_x = false;
        full_y = false;

        if (topology_ == Topology::Toroidal) {
            const double wx = static_cast<double>(wrap_coord(qx, world_width_));
            const double wy = static_cast<double>(wrap_coord(qy, world_height_));

            if (eff_r >= 0.5 * w_d) {
                full_x = true;
                min_cx = 0;
                max_cx = cols_ - 1;
            } else {
                min_cx = static_cast<int>(std::floor(((wx - eff_r) * cols_d) / w_d));
                max_cx = static_cast<int>(std::floor(((wx + eff_r) * cols_d) / w_d));
                if (static_cast<int64_t>(max_cx) - static_cast<int64_t>(min_cx) + 1 >= cols_) {
                    full_x = true;
                    min_cx = 0;
                    max_cx = cols_ - 1;
                }
            }

            if (eff_r >= 0.5 * h_d) {
                full_y = true;
                min_cy = 0;
                max_cy = rows_ - 1;
            } else {
                min_cy = static_cast<int>(std::floor(((wy - eff_r) * rows_d) / h_d));
                max_cy = static_cast<int>(std::floor(((wy + eff_r) * rows_d) / h_d));
                if (static_cast<int64_t>(max_cy) - static_cast<int64_t>(min_cy) + 1 >= rows_) {
                    full_y = true;
                    min_cy = 0;
                    max_cy = rows_ - 1;
                }
            }
            return true;
        }

        const double min_x_f = std::floor(((static_cast<double>(qx) - eff_r) * cols_d) / w_d);
        const double max_x_f = std::floor(((static_cast<double>(qx) + eff_r) * cols_d) / w_d);
        const double min_y_f = std::floor(((static_cast<double>(qy) - eff_r) * rows_d) / h_d);
        const double max_y_f = std::floor(((static_cast<double>(qy) + eff_r) * rows_d) / h_d);

        if (max_x_f < 0.0 || min_x_f >= cols_d ||
            max_y_f < 0.0 || min_y_f >= rows_d) {
            return false;
        }
        min_cx = static_cast<int>(std::clamp(min_x_f, 0.0, static_cast<double>(cols_ - 1)));
        max_cx = static_cast<int>(std::clamp(max_x_f, 0.0, static_cast<double>(cols_ - 1)));
        min_cy = static_cast<int>(std::clamp(min_y_f, 0.0, static_cast<double>(rows_ - 1)));
        max_cy = static_cast<int>(std::clamp(max_y_f, 0.0, static_cast<double>(rows_ - 1)));
        return true;
    }

    float world_width_ = 1.0f;
    float world_height_ = 1.0f;
    float cell_w_ = 1.0f;
    float cell_h_ = 1.0f;
    int cols_ = 0;
    int rows_ = 0;
    Topology topology_ = Topology::Toroidal;
    uint32_t max_entities_ = 0;
    uint32_t indexed_count_ = 0;
    uint32_t active_cell_count_ = 0;
    float max_entity_radius_ = 0.0f;

    std::vector<uint32_t> cell_counts_;
    std::vector<uint32_t> cell_offsets_;
    std::vector<uint32_t> entity_cell_;
    std::vector<uint32_t> entity_slot_in_cell_;
    std::vector<uint32_t> sorted_indices_;
    std::vector<uint32_t> active_cells_;
    std::vector<float> worker_max_radii_;
};

} // namespace cc
