#include "cc/entity_pool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cc {

namespace {

[[nodiscard]] inline float sanitize_finite(float v, float fallback = 0.0f) noexcept {
    return std::isfinite(v) ? v : fallback;
}

[[nodiscard]] inline float sanitize_min(float v, float min_val) noexcept {
    return (std::isfinite(v) && v > min_val) ? v : min_val;
}

[[nodiscard]] inline float sanitize_clamp(float v, float lo, float hi) noexcept {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : lo;
}

} // namespace

EntityPool::EntityPool(uint32_t capacity) {
    init(capacity);
}

void EntityPool::init(uint32_t capacity) {
    capacity_ = capacity;
    count_ = 0;
    next_id_ = 1;

    id.assign(capacity, 0ULL);
    parent_id.assign(capacity, 0ULL);
    species_id.assign(capacity, 0U);
    generation.assign(capacity, 0U);
    age_ticks.assign(capacity, 0U);
    spore_cooldown.assign(capacity, 0U);
    repro_cooldown.assign(capacity, 0U);
    flags.assign(capacity, 0U);

    x.assign(capacity, 0.0f);
    y.assign(capacity, 0.0f);
    angle.assign(capacity, 0.0f);
    vx.assign(capacity, 0.0f);
    vy.assign(capacity, 0.0f);
    omega.assign(capacity, 0.0f);
    radius.assign(capacity, 1.0f);
    mass.assign(capacity, 1.0f);
    inv_mass.assign(capacity, 1.0f);
    inertia.assign(capacity, 1.0f);
    inv_inertia.assign(capacity, 1.0f);
    drag.assign(capacity, 1.0f);

    energy.assign(capacity, 0.0f);
    max_energy.assign(capacity, 1.0f);
    hp.assign(capacity, 0.0f);
    max_hp.assign(capacity, 1.0f);
    biomass.assign(capacity, 0.0f);
    toxin_load.assign(capacity, 0.0f);
    color_r.assign(capacity, 0.0f);
    color_g.assign(capacity, 0.0f);
    color_b.assign(capacity, 0.0f);

    blueprint.assign(capacity, BodyBlueprint{});
    body.assign(capacity, BodyState{});
    traits.assign(capacity, PhysiologyTraits{});
    brain.assign(capacity, GpProgram{});
    brain_mem.assign(capacity, std::array<float, kGpMemoryCount>{});
    actuators.assign(capacity, ActuatorState{});
    vision.assign(capacity, VisionReading{});
    latch_type.assign(capacity, LatchType::None);
    latch_target.assign(capacity, kInvalidHandle);
    latch_local_cell.assign(capacity, 0U);
    latch_host_cell.assign(capacity, 0U);
    latch_anchor_x.assign(capacity, 0.0f);
    latch_anchor_y.assign(capacity, 0.0f);

    force_x.assign(capacity, 0.0f);
    force_y.assign(capacity, 0.0f);
    torque.assign(capacity, 0.0f);
    muscle_energy_burn.assign(capacity, 0.0f);
    sensed_sunlight.assign(capacity, 0.0f);
    sensed_temperature.assign(capacity, 0.0f);
    sensed_nutrient.assign(capacity, 0.0f);
    sensed_plant.assign(capacity, 0.0f);
    sensed_detritus.assign(capacity, 0.0f);
    sensed_flow_x.assign(capacity, 0.0f);
    sensed_flow_y.assign(capacity, 0.0f);
    sensed_pheromone_0.assign(capacity, 0.0f);
    sensed_pheromone_1.assign(capacity, 0.0f);
    sensed_pheromone_2.assign(capacity, 0.0f);
    sensed_pheromone_grad.assign(capacity, std::array<Vec2, 3>{});
    emit_pheromone_0.assign(capacity, 0.0f);
    emit_pheromone_1.assign(capacity, 0.0f);
    emit_pheromone_2.assign(capacity, 0.0f);
    nearest_dist_sq.assign(capacity, std::numeric_limits<float>::infinity());
    nearest_neighbor_dense.assign(capacity, EntityHandle::kInvalidSlot);
    neighbor_count.assign(capacity, 0U);
    touched_rock.assign(capacity, 0U);
    touched_entity.assign(capacity, 0U);

    dense_to_slot_.assign(capacity, EntityHandle::kInvalidSlot);
    slot_to_dense_.assign(capacity, EntityHandle::kInvalidSlot);
    slot_generation_.assign(capacity, 1U);
    free_slots_.resize(capacity);
    for (uint32_t i = 0; i < capacity; ++i) {
        free_slots_[i] = capacity - 1U - i;
    }
    free_top_ = capacity;
}

void EntityPool::clear() noexcept {
    for (uint32_t i = 0; i < count_; ++i) {
        const uint32_t slot = dense_to_slot_[i];
        dense_to_slot_[i] = EntityHandle::kInvalidSlot;
        slot_to_dense_[slot] = EntityHandle::kInvalidSlot;
        uint32_t gen = slot_generation_[slot] + 1U;
        if (gen == 0U) {
            gen = 1U;
        }
        slot_generation_[slot] = gen;
    }
    count_ = 0;
    for (uint32_t i = 0; i < capacity_; ++i) {
        free_slots_[i] = capacity_ - 1U - i;
    }
    free_top_ = capacity_;
}

void EntityPool::sync_body_scalars(uint32_t idx) noexcept {
    if (idx >= count_) {
        return;
    }
    const BodyState& b = body[idx];
    const float safe_r = sanitize_min(b.bounding_radius, 0.1f);
    const float safe_m = sanitize_min(b.total_mass, 1e-4f);
    const float safe_i = sanitize_min(b.total_inertia, 1e-4f);
    const float safe_max_e = sanitize_min(b.total_max_energy, 1e-4f);
    const float safe_max_hp = sanitize_min(b.total_max_hp, 1e-4f);

    radius[idx] = safe_r;
    mass[idx] = safe_m;
    inv_mass[idx] = 1.0f / safe_m;
    inertia[idx] = safe_i;
    inv_inertia[idx] = 1.0f / safe_i;
    drag[idx] = sanitize_min(b.total_drag, 0.0f);
    max_energy[idx] = safe_max_e;
    energy[idx] = std::clamp(energy[idx], 0.0f, safe_max_e);
    max_hp[idx] = safe_max_hp;
    hp[idx] = std::clamp(b.total_hp, 0.0f, safe_max_hp);
}

EntityHandle EntityPool::spawn(const EntitySpawnDesc& desc) noexcept {
    if (count_ >= capacity_ || free_top_ == 0U) {
        return kInvalidHandle;
    }

    const uint32_t slot = free_slots_[--free_top_];
    const uint32_t idx = count_++;

    dense_to_slot_[idx] = slot;
    slot_to_dense_[slot] = idx;

    id[idx] = next_id_++;
    parent_id[idx] = desc.parent_id;
    species_id[idx] = desc.species_id;
    generation[idx] = desc.generation;
    age_ticks[idx] = 0U;
    spore_cooldown[idx] = 0U;
    repro_cooldown[idx] = 0U;
    flags[idx] = static_cast<uint8_t>(desc.flags | kEntityFlagAlive);

    x[idx] = sanitize_finite(desc.x);
    y[idx] = sanitize_finite(desc.y);
    angle[idx] = wrap_angle(desc.angle);
    vx[idx] = sanitize_finite(desc.vx);
    vy[idx] = sanitize_finite(desc.vy);
    omega[idx] = sanitize_finite(desc.omega);

    traits[idx] = sanitize_traits(desc.traits);
    if (!desc.use_traits_color) {
        traits[idx].base_r = sanitize_clamp(desc.color_r, 0.0f, 1.0f);
        traits[idx].base_g = sanitize_clamp(desc.color_g, 0.0f, 1.0f);
        traits[idx].base_b = sanitize_clamp(desc.color_b, 0.0f, 1.0f);
    }

    if (desc.use_blueprint) {
        blueprint[idx] = sanitize_blueprint(desc.blueprint);
        const float c_rad = sanitize_min(desc.cell_radius, 0.5f);
        const float d_scale = sanitize_min(desc.drag_scale, 0.0f);
        init_body_state(body[idx], blueprint[idx], desc.initial_grown_cells, c_rad, d_scale);

        const float safe_max_e = sanitize_min(body[idx].total_max_energy, 1e-4f);
        max_energy[idx] = safe_max_e;
        if (std::isfinite(desc.initial_energy_ratio) && desc.initial_energy_ratio >= 0.0f) {
            energy[idx] = sanitize_clamp(safe_max_e * desc.initial_energy_ratio, 0.0f, safe_max_e);
        } else {
            energy[idx] = sanitize_clamp(desc.energy, 0.0f, safe_max_e);
        }

        sync_body_scalars(idx);
        biomass[idx] = (std::isfinite(desc.biomass) && desc.biomass > 0.0f)
            ? desc.biomass
            : body[idx].living_biomass;
    } else {
        BodyBlueprint single{};
        single.count = 1;
        single.cells[0] = {0, 0, CellType::Core, 0, 0};
        blueprint[idx] = single;

        const float safe_radius = sanitize_min(desc.radius, 0.1f);
        const float safe_mass = sanitize_min(desc.mass, 1e-4f);
        const float safe_inertia = sanitize_min(desc.inertia, 1e-4f);
        const float safe_drag = sanitize_min(desc.drag, 0.0f);
        const float safe_max_e = sanitize_min(desc.max_energy, 1e-4f);
        const float safe_max_hp = sanitize_min(desc.max_hp, 1e-4f);
        const float safe_hp = sanitize_clamp(desc.hp, 0.0f, safe_max_hp);

        BodyState b{};
        b.cell_radius = safe_radius;
        b.grown_mask = 1U;
        b.grown_count = 1U;
        b.cell_hp[0] = safe_hp;
        b.bounding_radius = safe_radius;
        b.total_mass = safe_mass;
        b.total_inertia = safe_inertia;
        b.total_drag = safe_drag;
        b.total_max_energy = safe_max_e;
        b.total_max_hp = safe_max_hp;
        b.total_hp = safe_hp;
        b.total_upkeep = cell_spec(CellType::Core).basal_upkeep;
        b.living_biomass = sanitize_min(desc.biomass, 0.0f);
        b.max_biomass = std::max(2.5f, b.living_biomass + 1.5f);
        b.type_counts[static_cast<uint8_t>(CellType::Core)] = 1U;
        body[idx] = b;

        radius[idx] = safe_radius;
        mass[idx] = safe_mass;
        inv_mass[idx] = 1.0f / safe_mass;
        inertia[idx] = safe_inertia;
        inv_inertia[idx] = 1.0f / safe_inertia;
        drag[idx] = safe_drag;
        max_energy[idx] = safe_max_e;
        energy[idx] = sanitize_clamp(desc.energy, 0.0f, safe_max_e);
        max_hp[idx] = safe_max_hp;
        hp[idx] = safe_hp;
        biomass[idx] = sanitize_min(desc.biomass, 0.0f);
    }

    toxin_load[idx] = 0.0f;
    color_r[idx] = traits[idx].base_r;
    color_g[idx] = traits[idx].base_g;
    color_b[idx] = traits[idx].base_b;

    if (desc.use_program) {
        brain[idx] = desc.program;
        sanitize_program(brain[idx]);
    } else {
        brain[idx] = GpProgram{};
    }
    brain_mem[idx].fill(0.0f);

    actuators[idx] = ActuatorState{};
    vision[idx] = VisionReading{};
    latch_type[idx] = LatchType::None;
    latch_target[idx] = kInvalidHandle;
    latch_local_cell[idx] = 0U;
    latch_host_cell[idx] = 0U;
    latch_anchor_x[idx] = 0.0f;
    latch_anchor_y[idx] = 0.0f;

    force_x[idx] = 0.0f;
    force_y[idx] = 0.0f;
    torque[idx] = 0.0f;
    muscle_energy_burn[idx] = 0.0f;
    sensed_sunlight[idx] = 0.0f;
    sensed_temperature[idx] = 0.0f;
    sensed_nutrient[idx] = 0.0f;
    sensed_plant[idx] = 0.0f;
    sensed_detritus[idx] = 0.0f;
    sensed_flow_x[idx] = 0.0f;
    sensed_flow_y[idx] = 0.0f;
    sensed_pheromone_0[idx] = 0.0f;
    sensed_pheromone_1[idx] = 0.0f;
    sensed_pheromone_2[idx] = 0.0f;
    sensed_pheromone_grad[idx] = {};
    emit_pheromone_0[idx] = 0.0f;
    emit_pheromone_1[idx] = 0.0f;
    emit_pheromone_2[idx] = 0.0f;
    nearest_dist_sq[idx] = std::numeric_limits<float>::infinity();
    nearest_neighbor_dense[idx] = EntityHandle::kInvalidSlot;
    neighbor_count[idx] = 0U;
    touched_rock[idx] = 0U;
    touched_entity[idx] = 0U;

    return EntityHandle{slot, slot_generation_[slot]};
}

bool EntityPool::despawn(EntityHandle handle) noexcept {
    const uint32_t dense_idx = resolve_dense(handle);
    if (dense_idx == EntityHandle::kInvalidSlot) {
        return false;
    }
    return despawn_dense(dense_idx);
}

bool EntityPool::despawn_dense(uint32_t dense_idx) noexcept {
    if (dense_idx >= count_) {
        return false;
    }

    const uint32_t removed_slot = dense_to_slot_[dense_idx];
    const uint32_t last_idx = count_ - 1U;

    if (dense_idx != last_idx) {
        copy_dense_entry(dense_idx, last_idx);
        const uint32_t moved_slot = dense_to_slot_[last_idx];
        dense_to_slot_[dense_idx] = moved_slot;
        slot_to_dense_[moved_slot] = dense_idx;
    }

    dense_to_slot_[last_idx] = EntityHandle::kInvalidSlot;
    slot_to_dense_[removed_slot] = EntityHandle::kInvalidSlot;

    uint32_t next_gen = slot_generation_[removed_slot] + 1U;
    if (next_gen == 0U) {
        next_gen = 1U;
    }
    slot_generation_[removed_slot] = next_gen;

    free_slots_[free_top_++] = removed_slot;
    --count_;
    return true;
}

bool EntityPool::is_alive(EntityHandle handle) const noexcept {
    return resolve_dense(handle) != EntityHandle::kInvalidSlot;
}

uint32_t EntityPool::resolve_dense(EntityHandle handle) const noexcept {
    if (handle.slot >= capacity_) {
        return EntityHandle::kInvalidSlot;
    }
    if (slot_generation_[handle.slot] != handle.generation) {
        return EntityHandle::kInvalidSlot;
    }
    return slot_to_dense_[handle.slot];
}

EntityHandle EntityPool::handle_at(uint32_t dense_idx) const noexcept {
    if (dense_idx >= count_) {
        return kInvalidHandle;
    }
    const uint32_t slot = dense_to_slot_[dense_idx];
    return EntityHandle{slot, slot_generation_[slot]};
}

void EntityPool::copy_dense_entry(uint32_t dst, uint32_t src) noexcept {
    id[dst] = id[src];
    parent_id[dst] = parent_id[src];
    species_id[dst] = species_id[src];
    generation[dst] = generation[src];
    age_ticks[dst] = age_ticks[src];
    spore_cooldown[dst] = spore_cooldown[src];
    repro_cooldown[dst] = repro_cooldown[src];
    flags[dst] = flags[src];

    x[dst] = x[src];
    y[dst] = y[src];
    angle[dst] = angle[src];
    vx[dst] = vx[src];
    vy[dst] = vy[src];
    omega[dst] = omega[src];
    radius[dst] = radius[src];
    mass[dst] = mass[src];
    inv_mass[dst] = inv_mass[src];
    inertia[dst] = inertia[src];
    inv_inertia[dst] = inv_inertia[src];
    drag[dst] = drag[src];

    energy[dst] = energy[src];
    max_energy[dst] = max_energy[src];
    hp[dst] = hp[src];
    max_hp[dst] = max_hp[src];
    biomass[dst] = biomass[src];
    toxin_load[dst] = toxin_load[src];
    color_r[dst] = color_r[src];
    color_g[dst] = color_g[src];
    color_b[dst] = color_b[src];

    blueprint[dst] = blueprint[src];
    body[dst] = body[src];
    traits[dst] = traits[src];
    brain[dst] = brain[src];
    brain_mem[dst] = brain_mem[src];
    actuators[dst] = actuators[src];
    vision[dst] = vision[src];
    latch_type[dst] = latch_type[src];
    latch_target[dst] = latch_target[src];
    latch_local_cell[dst] = latch_local_cell[src];
    latch_host_cell[dst] = latch_host_cell[src];
    latch_anchor_x[dst] = latch_anchor_x[src];
    latch_anchor_y[dst] = latch_anchor_y[src];

    force_x[dst] = force_x[src];
    force_y[dst] = force_y[src];
    torque[dst] = torque[src];
    muscle_energy_burn[dst] = muscle_energy_burn[src];
    sensed_sunlight[dst] = sensed_sunlight[src];
    sensed_temperature[dst] = sensed_temperature[src];
    sensed_nutrient[dst] = sensed_nutrient[src];
    sensed_plant[dst] = sensed_plant[src];
    sensed_detritus[dst] = sensed_detritus[src];
    sensed_flow_x[dst] = sensed_flow_x[src];
    sensed_flow_y[dst] = sensed_flow_y[src];
    sensed_pheromone_0[dst] = sensed_pheromone_0[src];
    sensed_pheromone_1[dst] = sensed_pheromone_1[src];
    sensed_pheromone_2[dst] = sensed_pheromone_2[src];
    sensed_pheromone_grad[dst] = sensed_pheromone_grad[src];
    emit_pheromone_0[dst] = emit_pheromone_0[src];
    emit_pheromone_1[dst] = emit_pheromone_1[src];
    emit_pheromone_2[dst] = emit_pheromone_2[src];
    nearest_dist_sq[dst] = nearest_dist_sq[src];
    nearest_neighbor_dense[dst] = nearest_neighbor_dense[src];
    neighbor_count[dst] = neighbor_count[src];
    touched_rock[dst] = touched_rock[src];
    touched_entity[dst] = touched_entity[src];
}

} // namespace cc
