#include "cc/spatial_hash.hpp"

#include <algorithm>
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
    cell_cursor_.assign(num_cells, 0U);
    entity_cell_.assign(max_entities_, 0U);
    sorted_indices_.assign(max_entities_, 0U);

    indexed_count_ = 0;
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

void SpatialHashGrid::rebuild(const float* xs, const float* ys, const float* radii, uint32_t count) noexcept {
    const uint32_t num_cells = static_cast<uint32_t>(cols_) * static_cast<uint32_t>(rows_);
    indexed_count_ = (xs != nullptr && ys != nullptr) ? std::min(count, max_entities_) : 0U;
    max_entity_radius_ = 0.0f;

    std::fill(cell_counts_.begin(), cell_counts_.end(), 0U);

    if (indexed_count_ == 0U || num_cells == 0U) {
        std::fill(cell_offsets_.begin(), cell_offsets_.end(), 0U);
        return;
    }

    for (uint32_t i = 0; i < indexed_count_; ++i) {
        const uint32_t c = cell_index_for(xs[i], ys[i]);
        entity_cell_[i] = c;
        ++cell_counts_[c];
        if (radii != nullptr && std::isfinite(radii[i]) && radii[i] > max_entity_radius_) {
            max_entity_radius_ = radii[i];
        }
    }

    uint32_t running = 0U;
    for (uint32_t c = 0; c < num_cells; ++c) {
        cell_offsets_[c] = running;
        cell_cursor_[c] = running;
        running += cell_counts_[c];
    }
    cell_offsets_[num_cells] = running;

    for (uint32_t i = 0; i < indexed_count_; ++i) {
        const uint32_t c = entity_cell_[i];
        sorted_indices_[cell_cursor_[c]++] = i;
    }
}

} // namespace cc
