#include "cc/world_objects.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace cc {

void WorldObjectPool::init(const WorldConfig& config) {
    capacity_ = config.max_world_objects;
    count_ = 0U;
    next_id_ = 1ULL;
    grid_w_ = std::max(1U, config.grid_width);
    grid_h_ = std::max(1U, config.grid_height);
    inv_cell_w_ = static_cast<float>(grid_w_) / std::max(config.world_width, 1e-4f);
    inv_cell_h_ = static_cast<float>(grid_h_) / std::max(config.world_height, 1e-4f);

    id.assign(capacity_, 0ULL);
    kind.assign(capacity_, 0U);
    x.assign(capacity_, 0.0f);
    y.assign(capacity_, 0.0f);
    z.assign(capacity_, 0.0f);
    vx.assign(capacity_, 0.0f);
    vy.assign(capacity_, 0.0f);
    vz.assign(capacity_, 0.0f);
    radius.assign(capacity_, 2.0f);
    biomass.assign(capacity_, 0.0f);
    energy.assign(capacity_, 0.0f);
    color_r.assign(capacity_, 0.5f);
    color_g.assign(capacity_, 0.5f);
    color_b.assign(capacity_, 0.5f);
    species_id.assign(capacity_, 0U);
    family_id.assign(capacity_, 0U);
    group_id.assign(capacity_, 0U);
    generation.assign(capacity_, 0U);
    parent_id.assign(capacity_, 0ULL);
    parent_handle.assign(capacity_, kInvalidHandle);
    carrier_handle.assign(capacity_, kInvalidHandle);
    incubation_progress.assign(capacity_, 0.0f);
    age_ticks.assign(capacity_, 0U);
    max_age_ticks.assign(capacity_, 3600U);
    birth_kind.assign(capacity_, 1U);
    sex.assign(capacity_, 0U);
    mutation_events.assign(capacity_, 0U);
    flags.assign(capacity_, 0U);
    egg_genome.assign(capacity_, Genome{});

    dense_to_slot_.assign(capacity_, WorldObjectHandle::kInvalidSlot);
    slot_to_dense_.assign(capacity_, WorldObjectHandle::kInvalidSlot);
    slot_generation_.assign(capacity_, 1U);
    free_slots_.resize(capacity_);
    for (uint32_t i = 0; i < capacity_; ++i) {
        free_slots_[i] = capacity_ - 1U - i;
    }
    free_top_ = capacity_;

    const size_t ncells = static_cast<size_t>(grid_w_) * static_cast<size_t>(grid_h_);
    active_cell_count_ = 0U;
    cell_offsets_.assign(ncells + 1U, 0U);
    cell_counts_.assign(ncells, 0U);
    obj_cell_.assign(capacity_, 0U);
    active_cells_.assign(std::min<size_t>(capacity_, ncells), 0U);
    sorted_indices_.assign(capacity_, 0U);
}

void WorldObjectPool::clear() noexcept {
    for (uint32_t i = 0; i < count_; ++i) {
        const uint32_t slot = dense_to_slot_[i];
        slot_to_dense_[slot] = WorldObjectHandle::kInvalidSlot;
        ++slot_generation_[slot];
        if (slot_generation_[slot] == 0U) {
            slot_generation_[slot] = 1U;
        }
    }
    for (uint32_t c = 0; c < active_cell_count_; ++c) {
        cell_counts_[active_cells_[c]] = 0U;
    }
    active_cell_count_ = 0U;
    count_ = 0U;
    for (uint32_t i = 0; i < capacity_; ++i) {
        free_slots_[i] = capacity_ - 1U - i;
    }
    free_top_ = capacity_;
}

WorldObjectHandle WorldObjectPool::spawn(
    const WorldObjectDesc& desc,
    const Genome* optional_egg_genome
) noexcept {
    if (count_ >= capacity_ || free_top_ == 0U) {
        return kInvalidObjectHandle;
    }
    const uint32_t slot = free_slots_[--free_top_];
    const uint32_t idx = count_++;

    dense_to_slot_[idx] = slot;
    slot_to_dense_[slot] = idx;

    id[idx] = next_id_++;
    kind[idx] = static_cast<uint8_t>(desc.kind) < kObjectKindCount
        ? static_cast<uint8_t>(desc.kind)
        : 0U;
    x[idx] = std::isfinite(desc.x) ? desc.x : 0.0f;
    y[idx] = std::isfinite(desc.y) ? desc.y : 0.0f;
    z[idx] = std::isfinite(desc.z) ? desc.z : 0.0f;
    vx[idx] = std::isfinite(desc.vx) ? desc.vx : 0.0f;
    vy[idx] = std::isfinite(desc.vy) ? desc.vy : 0.0f;
    vz[idx] = std::isfinite(desc.vz) ? desc.vz : 0.0f;
    radius[idx] = std::clamp(std::isfinite(desc.radius) ? desc.radius : 2.0f, 0.5f, kMaxWorldObjectRadius);
    biomass[idx] = (std::isfinite(desc.biomass) && desc.biomass > 0.0f) ? desc.biomass : 0.0f;
    energy[idx] = (std::isfinite(desc.energy) && desc.energy > 0.0f) ? desc.energy : 0.0f;
    color_r[idx] = std::clamp(std::isfinite(desc.color_r) ? desc.color_r : 0.5f, 0.0f, 1.0f);
    color_g[idx] = std::clamp(std::isfinite(desc.color_g) ? desc.color_g : 0.5f, 0.0f, 1.0f);
    color_b[idx] = std::clamp(std::isfinite(desc.color_b) ? desc.color_b : 0.5f, 0.0f, 1.0f);
    species_id[idx] = desc.species_id;
    family_id[idx] = desc.family_id;
    group_id[idx] = desc.group_id;
    generation[idx] = desc.generation;
    parent_id[idx] = desc.parent_id;
    parent_handle[idx] = desc.parent_handle;
    carrier_handle[idx] = kInvalidHandle;
    incubation_progress[idx] = 0.0f;
    age_ticks[idx] = 0U;
    max_age_ticks[idx] = std::max(1U, desc.max_age_ticks);
    birth_kind[idx] = desc.birth_kind;
    sex[idx] = desc.sex;
    mutation_events[idx] = desc.mutation_events;
    uint8_t fl = desc.flags;
    if (optional_egg_genome != nullptr) {
        egg_genome[idx] = *optional_egg_genome;
        fl = static_cast<uint8_t>(fl | kWorldObjectFlagHasGenome);
    } else {
        fl = static_cast<uint8_t>(fl & ~kWorldObjectFlagHasGenome);
    }
    flags[idx] = fl;

    return WorldObjectHandle{slot, slot_generation_[slot]};
}

bool WorldObjectPool::is_alive(WorldObjectHandle handle) const noexcept {
    if (!handle.is_valid() || handle.slot >= capacity_) {
        return false;
    }
    return slot_generation_[handle.slot] == handle.generation &&
           slot_to_dense_[handle.slot] != WorldObjectHandle::kInvalidSlot;
}

uint32_t WorldObjectPool::resolve_dense(WorldObjectHandle handle) const noexcept {
    if (!is_alive(handle)) {
        return WorldObjectHandle::kInvalidSlot;
    }
    return slot_to_dense_[handle.slot];
}

WorldObjectHandle WorldObjectPool::handle_at(uint32_t dense_idx) const noexcept {
    if (dense_idx >= count_) {
        return kInvalidObjectHandle;
    }
    const uint32_t slot = dense_to_slot_[dense_idx];
    return WorldObjectHandle{slot, slot_generation_[slot]};
}

bool WorldObjectPool::despawn(WorldObjectHandle handle) noexcept {
    const uint32_t dense = resolve_dense(handle);
    if (dense == WorldObjectHandle::kInvalidSlot) {
        return false;
    }
    return despawn_dense(dense);
}

bool WorldObjectPool::despawn_dense(uint32_t dense_idx) noexcept {
    if (dense_idx >= count_) {
        return false;
    }
    const uint32_t slot = dense_to_slot_[dense_idx];
    const uint32_t last_idx = count_ - 1U;

    if (dense_idx != last_idx) {
        const uint32_t moved_slot = dense_to_slot_[last_idx];
        copy_dense_entry(dense_idx, last_idx);
        dense_to_slot_[dense_idx] = moved_slot;
        slot_to_dense_[moved_slot] = dense_idx;
    }

    dense_to_slot_[last_idx] = WorldObjectHandle::kInvalidSlot;
    slot_to_dense_[slot] = WorldObjectHandle::kInvalidSlot;
    ++slot_generation_[slot];
    if (slot_generation_[slot] == 0U) {
        slot_generation_[slot] = 1U;
    }
    free_slots_[free_top_++] = slot;
    --count_;
    return true;
}

void WorldObjectPool::copy_dense_entry(uint32_t dst, uint32_t src) noexcept {
    id[dst] = id[src];
    kind[dst] = kind[src];
    x[dst] = x[src];
    y[dst] = y[src];
    z[dst] = z[src];
    vx[dst] = vx[src];
    vy[dst] = vy[src];
    vz[dst] = vz[src];
    radius[dst] = radius[src];
    biomass[dst] = biomass[src];
    energy[dst] = energy[src];
    color_r[dst] = color_r[src];
    color_g[dst] = color_g[src];
    color_b[dst] = color_b[src];
    species_id[dst] = species_id[src];
    family_id[dst] = family_id[src];
    group_id[dst] = group_id[src];
    generation[dst] = generation[src];
    parent_id[dst] = parent_id[src];
    parent_handle[dst] = parent_handle[src];
    carrier_handle[dst] = carrier_handle[src];
    incubation_progress[dst] = incubation_progress[src];
    age_ticks[dst] = age_ticks[src];
    max_age_ticks[dst] = max_age_ticks[src];
    birth_kind[dst] = birth_kind[src];
    sex[dst] = sex[src];
    mutation_events[dst] = mutation_events[src];
    flags[dst] = flags[src];
    if ((flags[src] & kWorldObjectFlagHasGenome) != 0U) {
        egg_genome[dst] = egg_genome[src];
    }
}

uint32_t WorldObjectPool::grid_cell_index(int gx, int gy, Topology topo) const noexcept {
    const int gw = static_cast<int>(grid_w_);
    const int gh = static_cast<int>(grid_h_);
    const int ix = (topo == Topology::Toroidal) ? wrap_grid_index(gx, gw) : clamp_grid_index(gx, gw);
    const int iy = (topo == Topology::Toroidal) ? wrap_grid_index(gy, gh) : clamp_grid_index(gy, gh);
    return static_cast<uint32_t>(iy) * grid_w_ + static_cast<uint32_t>(ix);
}

void WorldObjectPool::world_to_cell(float wx, float wy, const WorldConfig& config, int& gx, int& gy) const noexcept {
    const float nx = apply_topology_coord(wx, config.world_width, config.topology);
    const float ny = apply_topology_coord(wy, config.world_height, config.topology);
    gx = std::clamp(static_cast<int>(std::floor(nx * inv_cell_w_)), 0, static_cast<int>(grid_w_) - 1);
    gy = std::clamp(static_cast<int>(std::floor(ny * inv_cell_h_)), 0, static_cast<int>(grid_h_) - 1);
}

void WorldObjectPool::rebuild_spatial_grid(const WorldConfig& config) noexcept {
    for (uint32_t c = 0; c < active_cell_count_; ++c) {
        cell_counts_[active_cells_[c]] = 0U;
    }
    active_cell_count_ = 0U;
    if (count_ == 0U || grid_w_ == 0U || grid_h_ == 0U) {
        return;
    }

    for (uint32_t i = 0; i < count_; ++i) {
        int gx = 0;
        int gy = 0;
        world_to_cell(x[i], y[i], config, gx, gy);
        const uint32_t cell = static_cast<uint32_t>(gy) * grid_w_ + static_cast<uint32_t>(gx);
        obj_cell_[i] = cell;
        if (cell_counts_[cell] == 0U) {
            active_cells_[active_cell_count_++] = cell;
        }
        ++cell_counts_[cell];
    }

    uint32_t running = 0U;
    for (uint32_t c = 0; c < active_cell_count_; ++c) {
        const uint32_t cell = active_cells_[c];
        cell_offsets_[cell] = running;
        running += cell_counts_[cell];
        cell_counts_[cell] = 0U;
    }

    for (uint32_t i = 0; i < count_; ++i) {
        const uint32_t cell = obj_cell_[i];
        const uint32_t dst = cell_offsets_[cell] + cell_counts_[cell]++;
        sorted_indices_[dst] = i;
    }
}

float WorldObjectPool::consume_biomass(
    uint32_t dense_idx,
    float requested,
    bool* crossed_below_out,
    float threshold
) noexcept {
    if (crossed_below_out != nullptr) {
        *crossed_below_out = false;
    }
    if (dense_idx >= count_ || !std::isfinite(requested) || requested <= 0.0f) {
        return 0.0f;
    }
    const float avail = biomass[dense_idx];
    if (avail <= 0.0f) {
        return 0.0f;
    }
    const float taken = std::min(avail, requested);
    const float next = std::max(0.0f, avail - taken);
    biomass[dense_idx] = next;
    if (crossed_below_out != nullptr) {
        *crossed_below_out = (avail >= threshold && next < threshold);
    }
    return taken;
}

float WorldObjectPool::atomic_consume_biomass(
    uint32_t dense_idx,
    float requested,
    bool* crossed_below_out,
    float threshold
) noexcept {
    if (crossed_below_out != nullptr) {
        *crossed_below_out = false;
    }
    if (dense_idx >= count_ || !std::isfinite(requested) || requested <= 0.0f) {
        return 0.0f;
    }
    std::atomic_ref<float> ref(biomass[dense_idx]);
    float cur = ref.load(std::memory_order_relaxed);
    while (cur > 0.0f) {
        const float taken = std::min(cur, requested);
        const float next = std::max(0.0f, cur - taken);
        if (ref.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
            if (crossed_below_out != nullptr) {
                *crossed_below_out = (cur >= threshold && next < threshold);
            }
            return taken;
        }
    }
    return 0.0f;
}

WorldObjectQueryResult WorldObjectPool::find_nearest(
    float px,
    float py,
    float pz,
    float yaw_rad,
    float search_radius,
    uint8_t kind_mask,
    bool skip_carried,
    const WorldConfig& config
) const noexcept {
    WorldObjectQueryResult res{};
    if (count_ == 0U || !(search_radius > 0.0f) || kind_mask == 0U) {
        return res;
    }
    float best_d2 = search_radius * search_radius;
    float best_dx = 0.0f;
    float best_dy = 0.0f;

    query_circle(px, py, search_radius, config, [&](uint32_t idx, float dx, float dy, float /*d2_xy*/) {
        const uint8_t kbit = static_cast<uint8_t>(1U << kind[idx]);
        if ((kind_mask & kbit) == 0U) {
            return;
        }
        if (skip_carried && (flags[idx] & kWorldObjectFlagCarried) != 0U) {
            return;
        }
        const float bio = std::atomic_ref<const float>(biomass[idx]).load(std::memory_order_relaxed);
        if (bio <= 1e-5f) {
            return;
        }
        const float dz = z[idx] - pz;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2 || (d2 == best_d2 && idx < res.index)) {
            best_d2 = d2;
            best_dx = dx;
            best_dy = dy;
            res.index = idx;
        }
    });

    if (res.index != kInvalidObjectIdx) {
        res.distance = std::sqrt(best_d2);
        res.rel_yaw = wrap_angle(std::atan2(best_dy, best_dx) - yaw_rad);
    }
    return res;
}

WorldObjectSummary WorldObjectPool::compute_summary() const noexcept {
    WorldObjectSummary sum{};
    sum.total = count_;
    for (uint32_t i = 0; i < count_; ++i) {
        sum.total_biomass += static_cast<double>(biomass[i]);
        const ObjectKind k = static_cast<ObjectKind>(kind[i]);
        if (k == ObjectKind::Carcass) {
            ++sum.carcasses;
        } else if (k == ObjectKind::Egg) {
            ++sum.eggs;
        } else if (k == ObjectKind::FoodCache) {
            ++sum.food_caches;
        }
    }
    return sum;
}

double WorldObjectPool::total_biomass() const noexcept {
    double sum = 0.0;
    for (uint32_t i = 0; i < count_; ++i) {
        sum += static_cast<double>(biomass[i]);
    }
    return sum;
}

void WorldObjectPool::hash_state(StateHasher& hasher) const noexcept {
    hasher.mix_u32(count_);
    hasher.mix_u64(next_id_);
    for (uint32_t i = 0; i < count_; ++i) {
        hasher.mix_u64(id[i]);
        hasher.mix_u8(kind[i]);
        hasher.mix_f32(x[i]);
        hasher.mix_f32(y[i]);
        hasher.mix_f32(z[i]);
        hasher.mix_f32(vx[i]);
        hasher.mix_f32(vy[i]);
        hasher.mix_f32(vz[i]);
        hasher.mix_f32(radius[i]);
        hasher.mix_f32(biomass[i]);
        hasher.mix_f32(energy[i]);
        hasher.mix_f32(color_r[i]);
        hasher.mix_f32(color_g[i]);
        hasher.mix_f32(color_b[i]);
        hasher.mix_u32(species_id[i]);
        hasher.mix_u32(family_id[i]);
        hasher.mix_u32(group_id[i]);
        hasher.mix_u32(generation[i]);
        hasher.mix_u64(parent_id[i]);
        hasher.mix_u32(parent_handle[i].slot);
        hasher.mix_u32(parent_handle[i].generation);
        hasher.mix_u32(carrier_handle[i].slot);
        hasher.mix_u32(carrier_handle[i].generation);
        hasher.mix_f32(incubation_progress[i]);
        hasher.mix_u32(age_ticks[i]);
        hasher.mix_u32(max_age_ticks[i]);
        hasher.mix_u8(birth_kind[i]);
        hasher.mix_u8(sex[i]);
        hasher.mix_u32(mutation_events[i]);
        hasher.mix_u8(flags[i]);
        if ((flags[i] & kWorldObjectFlagHasGenome) != 0U) {
            hash_genome(egg_genome[i], hasher);
        }
    }
}

} // namespace cc
