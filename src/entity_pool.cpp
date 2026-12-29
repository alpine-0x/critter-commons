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

[[nodiscard]] inline float sanitize_clamp(float v, float lo, float hi, float fallback) noexcept {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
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
    z.assign(capacity, 0.0f);
    yaw.assign(capacity, 0.0f);
    pitch.assign(capacity, 0.0f);
    roll.assign(capacity, 0.0f);
    vx.assign(capacity, 0.0f);
    vy.assign(capacity, 0.0f);
    vz.assign(capacity, 0.0f);
    omega_yaw.assign(capacity, 0.0f);
    omega_pitch.assign(capacity, 0.0f);
    omega_roll.assign(capacity, 0.0f);
    gait_phase.assign(capacity, 0.0f);
    radius.assign(capacity, 1.0f);
    mass.assign(capacity, 1.0f);
    inv_mass.assign(capacity, 1.0f);
    inertia.assign(capacity, 1.0f);
    inv_inertia.assign(capacity, 1.0f);
    inv_inertia_3d.assign(capacity, Vec3{1.0f, 1.0f, 1.0f});
    drag.assign(capacity, 1.0f);

    energy.assign(capacity, 0.0f);
    max_energy.assign(capacity, 1.0f);
    hp.assign(capacity, 0.0f);
    max_hp.assign(capacity, 1.0f);
    biomass.assign(capacity, 0.0f);
    toxin_load.assign(capacity, 0.0f);
    oxygen.assign(capacity, 1.0f);
    hydration.assign(capacity, 1.0f);
    limb_contact_frac.assign(capacity, 0.0f);
    color_r.assign(capacity, 0.0f);
    color_g.assign(capacity, 0.0f);
    color_b.assign(capacity, 0.0f);

    organ_mask.assign(capacity, 1U);
    sim_lod_tier.assign(capacity, 0U);
    pattern_byte_cached.assign(capacity, 0U);
    display_cached.assign(capacity, 0.0f);
    glow_cached.assign(capacity, 0.0f);
    core_rz_cached.assign(capacity, 1.0f);
    diet_cached.assign(capacity, 0.0f);
    sociability_cached.assign(capacity, 0.35f);
    dom_drive_cached.assign(capacity, 0.35f);
    pack_coord_cached.assign(capacity, 0.30f);
    cached_prop_force_local.assign(capacity, Vec3{});
    cached_prop_torque_local.assign(capacity, Vec3{});
    cached_prop_burn.assign(capacity, 0.0f);

    stun_ticks.assign(capacity, 0U);
    web_ticks.assign(capacity, 0U);
    web_anchor_x.assign(capacity, 0.0f);
    web_anchor_y.assign(capacity, 0.0f);
    web_anchor_z.assign(capacity, 0.0f);
    vocal_cooldown.assign(capacity, 0U);
    launch_cooldown.assign(capacity, 0U);
    shock_cooldown.assign(capacity, 0U);

    blueprint.assign(capacity, BodyBlueprint{});
    body.assign(capacity, BodyState{});
    traits.assign(capacity, PhysiologyTraits{});
    brain.assign(capacity, BrainGenome{});
    brain_state.assign(capacity, BrainRuntimeState{});
    actuators.assign(capacity, ActuatorState{});
    vision.assign(capacity, MultiVisionReading{});
    latch_type.assign(capacity, LatchType::None);
    latch_target.assign(capacity, kInvalidHandle);
    carried_object_handle.assign(capacity, kInvalidObjectHandle);
    latch_local_cell.assign(capacity, 0U);
    latch_host_cell.assign(capacity, 0U);
    latch_anchor_x.assign(capacity, 0.0f);
    latch_anchor_y.assign(capacity, 0.0f);
    latch_anchor_z.assign(capacity, 0.0f);

    sex.assign(capacity, BiologicalSex::Hermaphrodite);
    group_id.assign(capacity, 0U);
    family_id.assign(capacity, 0U);
    social_role.assign(capacity, SocialRole::Solitary);
    dominance_score.assign(capacity, 0.0f);
    dominance_elo.assign(capacity, 0.0f);
    dominance_wins.assign(capacity, 0U);
    dominance_cooldown.assign(capacity, 0U);
    group_alpha.assign(capacity, kInvalidHandle);
    family_parent.assign(capacity, kInvalidHandle);
    pack_target.assign(capacity, kInvalidHandle);
    pack_target_timer.assign(capacity, 0U);
    alarm_level.assign(capacity, 0.0f);
    isolation_ticks.assign(capacity, 0U);
    group_size_cached.assign(capacity, 0U);
    social_activity_flags.assign(capacity, 0U);
    spar_partner.assign(capacity, kInvalidHandle);
    courtship_display_score.assign(capacity, 0.0f);
    courtship_song_score.assign(capacity, 0.0f);

    force_x.assign(capacity, 0.0f);
    force_y.assign(capacity, 0.0f);
    force_z.assign(capacity, 0.0f);
    torque_yaw.assign(capacity, 0.0f);
    torque_pitch.assign(capacity, 0.0f);
    torque_roll.assign(capacity, 0.0f);
    muscle_energy_burn.assign(capacity, 0.0f);
    sensed_sunlight.assign(capacity, 0.0f);
    sensed_temperature.assign(capacity, 0.0f);
    sensed_nutrient.assign(capacity, 0.0f);
    sensed_plant.assign(capacity, 0.0f);
    sensed_detritus.assign(capacity, 0.0f);
    sensed_water_depth.assign(capacity, 0.0f);
    sensed_slope_fwd.assign(capacity, 0.0f);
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
    sensed_social_ang.assign(capacity, 0.0f);
    sensed_social_dist.assign(capacity, 1.0f);
    sensed_kin_density.assign(capacity, 0.0f);
    sensed_dom_diff.assign(capacity, 0.0f);
    sensed_pack_target_ang.assign(capacity, 0.0f);
    sensed_group_alarm.assign(capacity, 0.0f);
    sensed_herd_align_dir.assign(capacity, Vec2{});
    sensed_altitude.assign(capacity, 0.0f);
    sensed_updraft.assign(capacity, 0.0f);
    sensed_micro_dist.assign(capacity, 1.0f);
    sensed_micro_ang.assign(capacity, 0.0f);
    nearest_micro_idx.assign(capacity, EntityHandle::kInvalidSlot);
    sensed_sound_intensity.assign(capacity, 0.0f);
    sensed_sound_ang.assign(capacity, 0.0f);
    sensed_sound_pitch.assign(capacity, 0.0f);
    sensed_sound_is_kin.assign(capacity, 0.0f);
    sensed_shelter.assign(capacity, 0.0f);

    dense_to_slot_.assign(capacity, EntityHandle::kInvalidSlot);
    slot_to_dense_.assign(capacity, EntityHandle::kInvalidSlot);
    slot_generation_.assign(capacity, 1U);
    free_slots_.resize(capacity);
    for (uint32_t i = 0; i < capacity; ++i) {
        free_slots_[i] = capacity - 1U - i;
    }
    free_top_ = capacity;

    if (capacity == 0U) {
        id_hash_mask_ = 0U;
        id_hash_keys_.clear();
        id_hash_slots_.clear();
    } else {
        uint32_t table_sz = 16U;
        const uint64_t min_sz = static_cast<uint64_t>(capacity) * 2ULL;
        while (static_cast<uint64_t>(table_sz) < min_sz && table_sz < (1U << 30U)) {
            table_sz <<= 1U;
        }
        id_hash_mask_ = table_sz - 1U;
        id_hash_keys_.assign(table_sz, 0ULL);
        id_hash_slots_.assign(table_sz, EntityHandle::kInvalidSlot);
    }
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
    if (!id_hash_keys_.empty()) {
        std::fill(id_hash_keys_.begin(), id_hash_keys_.end(), 0ULL);
        std::fill(id_hash_slots_.begin(), id_hash_slots_.end(), EntityHandle::kInvalidSlot);
    }
}

uint32_t EntityPool::hash_entity_id(uint64_t entity_id) const noexcept {
    uint64_t h = entity_id * 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 27U);
    return static_cast<uint32_t>(h) & id_hash_mask_;
}

void EntityPool::id_hash_insert(uint64_t entity_id, uint32_t slot) noexcept {
    if (entity_id == 0ULL || id_hash_keys_.empty()) {
        return;
    }
    uint32_t pos = hash_entity_id(entity_id);
    for (uint32_t step = 0; step <= id_hash_mask_; ++step) {
        const uint64_t k = id_hash_keys_[pos];
        if (k == 0ULL || k == entity_id) {
            id_hash_keys_[pos] = entity_id;
            id_hash_slots_[pos] = slot;
            return;
        }
        pos = (pos + 1U) & id_hash_mask_;
    }
}

void EntityPool::id_hash_erase(uint64_t entity_id) noexcept {
    if (entity_id == 0ULL || id_hash_keys_.empty()) {
        return;
    }
    uint32_t i = hash_entity_id(entity_id);
    for (uint32_t step = 0; step <= id_hash_mask_; ++step) {
        const uint64_t k = id_hash_keys_[i];
        if (k == 0ULL) {
            return;
        }
        if (k == entity_id) {
            break;
        }
        i = (i + 1U) & id_hash_mask_;
    }
    if (id_hash_keys_[i] != entity_id) {
        return;
    }

    uint32_t j = i;
    for (;;) {
        j = (j + 1U) & id_hash_mask_;
        const uint64_t kj = id_hash_keys_[j];
        if (kj == 0ULL) {
            id_hash_keys_[i] = 0ULL;
            id_hash_slots_[i] = EntityHandle::kInvalidSlot;
            return;
        }
        const uint32_t r = hash_entity_id(kj);
        const bool cyclic_in_i_j = (i <= j) ? (r > i && r <= j) : (r > i || r <= j);
        if (!cyclic_in_i_j) {
            id_hash_keys_[i] = kj;
            id_hash_slots_[i] = id_hash_slots_[j];
            i = j;
        }
    }
}

uint32_t EntityPool::find_dense_by_id(uint64_t entity_id) const noexcept {
    if (entity_id == 0ULL || count_ == 0U) {
        return EntityHandle::kInvalidSlot;
    }
    if (!id_hash_keys_.empty()) {
        uint32_t pos = hash_entity_id(entity_id);
        for (uint32_t step = 0; step <= id_hash_mask_; ++step) {
            const uint64_t k = id_hash_keys_[pos];
            if (k == 0ULL) {
                return EntityHandle::kInvalidSlot;
            }
            if (k == entity_id) {
                const uint32_t slot = id_hash_slots_[pos];
                return (slot < capacity_) ? slot_to_dense_[slot] : EntityHandle::kInvalidSlot;
            }
            pos = (pos + 1U) & id_hash_mask_;
        }
        return EntityHandle::kInvalidSlot;
    }
    for (uint32_t i = 0; i < count_; ++i) {
        if (id[i] == entity_id) {
            return i;
        }
    }
    return EntityHandle::kInvalidSlot;
}

void EntityPool::sync_trait_scalars(uint32_t idx) noexcept {
    if (idx >= count_) {
        return;
    }
    const PhysiologyTraits& tr = traits[idx];
    diet_cached[idx] = tr.diet;
    sociability_cached[idx] = tr.sociability;
    dom_drive_cached[idx] = tr.dominance_drive;
    pack_coord_cached[idx] = tr.pack_coordination;
    pattern_byte_cached[idx] = pack_skin_pattern_byte(tr);
}

void EntityPool::rebuild_derived_caches() noexcept {
    if (!id_hash_keys_.empty()) {
        std::fill(id_hash_keys_.begin(), id_hash_keys_.end(), 0ULL);
        std::fill(id_hash_slots_.begin(), id_hash_slots_.end(), EntityHandle::kInvalidSlot);
    }
    for (uint32_t i = 0; i < count_; ++i) {
        if (dense_to_slot_[i] < capacity_) {
            id_hash_insert(id[i], dense_to_slot_[i]);
        }
        organ_mask[i] = pack_organ_mask(body[i].type_counts);
        core_rz_cached[i] = std::max(0.5f, blueprint[i].segments[0].radius_y);
        sync_trait_scalars(i);
        sim_lod_tier[i] = 0U;
        display_cached[i] = sanitize_clamp(actuators[i].display, 0.0f, 1.0f, 0.0f);
        glow_cached[i] = sanitize_clamp(actuators[i].color_glow, 0.0f, 1.0f, 0.0f);
        cached_prop_force_local[i] = Vec3{};
        cached_prop_torque_local[i] = Vec3{};
        cached_prop_burn[i] = 0.0f;
    }
}

void EntityPool::sync_body_scalars(uint32_t idx) noexcept {
    if (idx >= count_) {
        return;
    }
    const BodyState& b = body[idx];
    const float safe_r = sanitize_min(b.bounding_radius, 0.1f);
    const float safe_m = sanitize_min(b.total_mass, 1e-4f);
    const float safe_ix = sanitize_min(b.inertia_diag.x, 1e-4f);
    const float safe_iy = sanitize_min(b.inertia_diag.y, 1e-4f);
    const float safe_iz = sanitize_min(b.inertia_diag.z, 1e-4f);
    const float safe_i = sanitize_min(b.total_inertia, 1e-4f);
    const float safe_max_e = sanitize_min(b.total_max_energy, 1e-4f);
    const float safe_max_hp = sanitize_min(b.total_max_hp, 1e-4f);

    radius[idx] = safe_r;
    mass[idx] = safe_m;
    inv_mass[idx] = 1.0f / safe_m;
    inertia[idx] = safe_i;
    inv_inertia[idx] = 1.0f / safe_i;
    inv_inertia_3d[idx] = {1.0f / safe_ix, 1.0f / safe_iy, 1.0f / safe_iz};
    drag[idx] = sanitize_min(b.total_drag, 0.0f);
    max_energy[idx] = safe_max_e;
    energy[idx] = sanitize_clamp(energy[idx], 0.0f, safe_max_e, 0.0f);
    max_hp[idx] = safe_max_hp;
    hp[idx] = sanitize_clamp(b.total_hp, 0.0f, safe_max_hp, 0.0f);
    organ_mask[idx] = pack_organ_mask(b.type_counts);
    core_rz_cached[idx] = std::max(0.5f, blueprint[idx].segments[0].radius_y);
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
    id_hash_insert(id[idx], slot);
    parent_id[idx] = desc.parent_id;
    species_id[idx] = desc.species_id;
    generation[idx] = desc.generation;
    age_ticks[idx] = 0U;
    spore_cooldown[idx] = 0U;
    repro_cooldown[idx] = 0U;
    flags[idx] = static_cast<uint8_t>(desc.flags | kEntityFlagAlive);

    x[idx] = sanitize_finite(desc.x);
    y[idx] = sanitize_finite(desc.y);
    z[idx] = sanitize_finite(desc.z);
    yaw[idx] = wrap_angle(desc.yaw);
    pitch[idx] = sanitize_clamp(desc.pitch, -1.45f, 1.45f, 0.0f);
    roll[idx] = wrap_angle(desc.roll);
    vx[idx] = sanitize_finite(desc.vx);
    vy[idx] = sanitize_finite(desc.vy);
    vz[idx] = sanitize_finite(desc.vz);
    omega_yaw[idx] = sanitize_finite(desc.omega_yaw);
    omega_pitch[idx] = sanitize_finite(desc.omega_pitch);
    omega_roll[idx] = sanitize_finite(desc.omega_roll);
    gait_phase[idx] = wrap_angle(desc.gait_phase);

    traits[idx] = sanitize_traits(desc.traits);
    if (!desc.use_traits_color) {
        traits[idx].base_r = sanitize_clamp(desc.color_r, 0.0f, 1.0f, 0.3f);
        traits[idx].base_g = sanitize_clamp(desc.color_g, 0.0f, 1.0f, 0.8f);
        traits[idx].base_b = sanitize_clamp(desc.color_b, 0.0f, 1.0f, 0.4f);
    }

    if (desc.use_blueprint) {
        blueprint[idx] = sanitize_blueprint(desc.blueprint);
        const float d_scale = sanitize_min(desc.drag_scale, 0.0f);
        init_body_state(body[idx], blueprint[idx], desc.initial_grown_segments, d_scale);

        const float safe_max_e = sanitize_min(body[idx].total_max_energy, 1e-4f);
        max_energy[idx] = safe_max_e;
        if (std::isfinite(desc.initial_energy_ratio) && desc.initial_energy_ratio >= 0.0f) {
            energy[idx] = sanitize_clamp(safe_max_e * desc.initial_energy_ratio, 0.0f, safe_max_e, 0.0f);
        } else {
            energy[idx] = sanitize_clamp(desc.energy, 0.0f, safe_max_e, 0.0f);
        }

        sync_body_scalars(idx);
        biomass[idx] = (std::isfinite(desc.biomass) && desc.biomass > 0.0f)
            ? desc.biomass
            : body[idx].living_biomass;
    } else {
        BodyBlueprint single{};
        single.count = 1;
        single.segments[0] = sanitize_segment(SegmentGene{}, true);
        blueprint[idx] = single;

        const float safe_radius = sanitize_min(desc.radius, 0.1f);
        const float safe_mass = sanitize_min(desc.mass, 1e-4f);
        const float safe_inertia = sanitize_min(desc.inertia, 1e-4f);
        const float safe_drag = sanitize_min(desc.drag, 0.0f);
        const float safe_max_e = sanitize_min(desc.max_energy, 1e-4f);
        const float safe_max_hp = sanitize_min(desc.max_hp, 1e-4f);
        const float safe_hp = sanitize_clamp(desc.hp, 0.0f, safe_max_hp, 0.0f);

        BodyState b{};
        b.grown_mask = 1U;
        b.grown_count = 1U;
        b.segment_hp[0] = safe_hp;
        b.bounding_radius = safe_radius;
        b.total_mass = safe_mass;
        b.inertia_diag = {safe_inertia, safe_inertia, safe_inertia};
        b.total_inertia = safe_inertia;
        b.total_fin_area = segment_fin_area(single.segments[0]);
        b.total_drag = safe_drag;
        b.total_max_energy = safe_max_e;
        b.total_max_hp = safe_max_hp;
        b.total_hp = safe_hp;
        b.total_upkeep = organ_spec(OrganType::Core).basal_upkeep;
        b.living_biomass = sanitize_min(desc.biomass, 0.0f);
        b.max_biomass = std::max(2.5f, b.living_biomass + 1.5f);
        b.type_counts[static_cast<uint8_t>(OrganType::Core)] = 1U;
        const float half_l = 0.5f * single.segments[0].length;
        b.poses[0].local_joint = {-half_l, 0.0f, 0.0f};
        b.poses[0].local_tip = {half_l, 0.0f, 0.0f};
        b.poses[0].local_orient = Quat::identity();
        body[idx] = b;

        radius[idx] = safe_radius;
        mass[idx] = safe_mass;
        inv_mass[idx] = 1.0f / safe_mass;
        inertia[idx] = safe_inertia;
        inv_inertia[idx] = 1.0f / safe_inertia;
        inv_inertia_3d[idx] = {1.0f / safe_inertia, 1.0f / safe_inertia, 1.0f / safe_inertia};
        drag[idx] = safe_drag;
        max_energy[idx] = safe_max_e;
        energy[idx] = sanitize_clamp(desc.energy, 0.0f, safe_max_e, 0.0f);
        max_hp[idx] = safe_max_hp;
        hp[idx] = safe_hp;
        biomass[idx] = sanitize_min(desc.biomass, 0.0f);
        organ_mask[idx] = pack_organ_mask(b.type_counts);
        core_rz_cached[idx] = std::max(0.5f, single.segments[0].radius_y);
    }

    sync_trait_scalars(idx);
    sim_lod_tier[idx] = 0U;
    display_cached[idx] = 0.0f;
    glow_cached[idx] = 0.0f;
    cached_prop_force_local[idx] = Vec3{};
    cached_prop_torque_local[idx] = Vec3{};
    cached_prop_burn[idx] = 0.0f;

    toxin_load[idx] = 0.0f;
    oxygen[idx] = sanitize_clamp(desc.oxygen, 0.0f, 1.0f, 1.0f);
    hydration[idx] = sanitize_clamp(desc.hydration, 0.0f, 1.0f, 1.0f);
    limb_contact_frac[idx] = 0.0f;
    color_r[idx] = traits[idx].base_r;
    color_g[idx] = traits[idx].base_g;
    color_b[idx] = traits[idx].base_b;

    if (desc.use_brain) {
        brain[idx] = desc.brain;
        sanitize_brain(brain[idx]);
    } else {
        brain[idx] = BrainGenome{};
    }
    init_brain_runtime(
        brain_state[idx],
        brain[idx],
        energy[idx] / std::max(max_energy[idx], 1e-4f),
        hp[idx] / std::max(max_hp[idx], 1e-4f),
        0.0f
    );

    actuators[idx] = ActuatorState{};
    vision[idx] = MultiVisionReading{};
    latch_type[idx] = LatchType::None;
    latch_target[idx] = kInvalidHandle;
    carried_object_handle[idx] = kInvalidObjectHandle;
    latch_local_cell[idx] = 0U;
    latch_host_cell[idx] = 0U;
    latch_anchor_x[idx] = 0.0f;
    latch_anchor_y[idx] = 0.0f;
    latch_anchor_z[idx] = 0.0f;

    stun_ticks[idx] = 0U;
    web_ticks[idx] = 0U;
    web_anchor_x[idx] = 0.0f;
    web_anchor_y[idx] = 0.0f;
    web_anchor_z[idx] = 0.0f;
    vocal_cooldown[idx] = 0U;
    launch_cooldown[idx] = 0U;
    shock_cooldown[idx] = 0U;

    sex[idx] = static_cast<uint8_t>(desc.sex) < static_cast<uint8_t>(BiologicalSex::Count)
        ? desc.sex
        : BiologicalSex::Hermaphrodite;
    group_id[idx] = desc.group_id;
    family_id[idx] = desc.family_id;
    social_role[idx] = static_cast<uint8_t>(desc.social_role) < static_cast<uint8_t>(SocialRole::Count)
        ? desc.social_role
        : SocialRole::Solitary;
    dominance_score[idx] = 0.0f;
    dominance_elo[idx] = 0.0f;
    dominance_wins[idx] = 0U;
    dominance_cooldown[idx] = 0U;
    group_alpha[idx] = kInvalidHandle;
    family_parent[idx] = desc.family_parent;
    pack_target[idx] = kInvalidHandle;
    pack_target_timer[idx] = 0U;
    alarm_level[idx] = 0.0f;
    isolation_ticks[idx] = 0U;
    group_size_cached[idx] = desc.group_id != 0U ? 1U : 0U;
    social_activity_flags[idx] = 0U;
    spar_partner[idx] = kInvalidHandle;
    courtship_display_score[idx] = 0.0f;
    courtship_song_score[idx] = 0.0f;

    force_x[idx] = 0.0f;
    force_y[idx] = 0.0f;
    force_z[idx] = 0.0f;
    torque_yaw[idx] = 0.0f;
    torque_pitch[idx] = 0.0f;
    torque_roll[idx] = 0.0f;
    muscle_energy_burn[idx] = 0.0f;
    sensed_sunlight[idx] = 0.0f;
    sensed_temperature[idx] = 0.0f;
    sensed_nutrient[idx] = 0.0f;
    sensed_plant[idx] = 0.0f;
    sensed_detritus[idx] = 0.0f;
    sensed_water_depth[idx] = 0.0f;
    sensed_slope_fwd[idx] = 0.0f;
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
    sensed_social_ang[idx] = 0.0f;
    sensed_social_dist[idx] = 1.0f;
    sensed_kin_density[idx] = 0.0f;
    sensed_dom_diff[idx] = 0.0f;
    sensed_pack_target_ang[idx] = 0.0f;
    sensed_group_alarm[idx] = 0.0f;
    sensed_herd_align_dir[idx] = Vec2{};
    sensed_altitude[idx] = 0.0f;
    sensed_updraft[idx] = 0.0f;
    sensed_micro_dist[idx] = 1.0f;
    sensed_micro_ang[idx] = 0.0f;
    nearest_micro_idx[idx] = EntityHandle::kInvalidSlot;
    sensed_sound_intensity[idx] = 0.0f;
    sensed_sound_ang[idx] = 0.0f;
    sensed_sound_pitch[idx] = 0.0f;
    sensed_sound_is_kin[idx] = 0.0f;
    sensed_shelter[idx] = 0.0f;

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

    const uint64_t removed_id = id[dense_idx];
    const uint32_t removed_slot = dense_to_slot_[dense_idx];
    const uint32_t last_idx = count_ - 1U;

    id_hash_erase(removed_id);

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
    z[dst] = z[src];
    yaw[dst] = yaw[src];
    pitch[dst] = pitch[src];
    roll[dst] = roll[src];
    vx[dst] = vx[src];
    vy[dst] = vy[src];
    vz[dst] = vz[src];
    omega_yaw[dst] = omega_yaw[src];
    omega_pitch[dst] = omega_pitch[src];
    omega_roll[dst] = omega_roll[src];
    gait_phase[dst] = gait_phase[src];
    radius[dst] = radius[src];
    mass[dst] = mass[src];
    inv_mass[dst] = inv_mass[src];
    inertia[dst] = inertia[src];
    inv_inertia[dst] = inv_inertia[src];
    inv_inertia_3d[dst] = inv_inertia_3d[src];
    drag[dst] = drag[src];

    energy[dst] = energy[src];
    max_energy[dst] = max_energy[src];
    hp[dst] = hp[src];
    max_hp[dst] = max_hp[src];
    biomass[dst] = biomass[src];
    toxin_load[dst] = toxin_load[src];
    oxygen[dst] = oxygen[src];
    hydration[dst] = hydration[src];
    limb_contact_frac[dst] = limb_contact_frac[src];
    color_r[dst] = color_r[src];
    color_g[dst] = color_g[src];
    color_b[dst] = color_b[src];

    organ_mask[dst] = organ_mask[src];
    sim_lod_tier[dst] = sim_lod_tier[src];
    pattern_byte_cached[dst] = pattern_byte_cached[src];
    display_cached[dst] = display_cached[src];
    glow_cached[dst] = glow_cached[src];
    core_rz_cached[dst] = core_rz_cached[src];
    diet_cached[dst] = diet_cached[src];
    sociability_cached[dst] = sociability_cached[src];
    dom_drive_cached[dst] = dom_drive_cached[src];
    pack_coord_cached[dst] = pack_coord_cached[src];
    cached_prop_force_local[dst] = cached_prop_force_local[src];
    cached_prop_torque_local[dst] = cached_prop_torque_local[src];
    cached_prop_burn[dst] = cached_prop_burn[src];

    stun_ticks[dst] = stun_ticks[src];
    web_ticks[dst] = web_ticks[src];
    web_anchor_x[dst] = web_anchor_x[src];
    web_anchor_y[dst] = web_anchor_y[src];
    web_anchor_z[dst] = web_anchor_z[src];
    vocal_cooldown[dst] = vocal_cooldown[src];
    launch_cooldown[dst] = launch_cooldown[src];
    shock_cooldown[dst] = shock_cooldown[src];

    blueprint[dst] = blueprint[src];
    body[dst] = body[src];
    traits[dst] = traits[src];
    brain[dst] = brain[src];
    brain_state[dst] = brain_state[src];
    actuators[dst] = actuators[src];
    vision[dst] = vision[src];
    latch_type[dst] = latch_type[src];
    latch_target[dst] = latch_target[src];
    carried_object_handle[dst] = carried_object_handle[src];
    latch_local_cell[dst] = latch_local_cell[src];
    latch_host_cell[dst] = latch_host_cell[src];
    latch_anchor_x[dst] = latch_anchor_x[src];
    latch_anchor_y[dst] = latch_anchor_y[src];
    latch_anchor_z[dst] = latch_anchor_z[src];

    sex[dst] = sex[src];
    group_id[dst] = group_id[src];
    family_id[dst] = family_id[src];
    social_role[dst] = social_role[src];
    dominance_score[dst] = dominance_score[src];
    dominance_elo[dst] = dominance_elo[src];
    dominance_wins[dst] = dominance_wins[src];
    dominance_cooldown[dst] = dominance_cooldown[src];
    group_alpha[dst] = group_alpha[src];
    family_parent[dst] = family_parent[src];
    pack_target[dst] = pack_target[src];
    pack_target_timer[dst] = pack_target_timer[src];
    alarm_level[dst] = alarm_level[src];
    isolation_ticks[dst] = isolation_ticks[src];
    group_size_cached[dst] = group_size_cached[src];
    social_activity_flags[dst] = social_activity_flags[src];
    spar_partner[dst] = spar_partner[src];
    courtship_display_score[dst] = courtship_display_score[src];
    courtship_song_score[dst] = courtship_song_score[src];

    force_x[dst] = force_x[src];
    force_y[dst] = force_y[src];
    force_z[dst] = force_z[src];
    torque_yaw[dst] = torque_yaw[src];
    torque_pitch[dst] = torque_pitch[src];
    torque_roll[dst] = torque_roll[src];
    muscle_energy_burn[dst] = muscle_energy_burn[src];
    sensed_sunlight[dst] = sensed_sunlight[src];
    sensed_temperature[dst] = sensed_temperature[src];
    sensed_nutrient[dst] = sensed_nutrient[src];
    sensed_plant[dst] = sensed_plant[src];
    sensed_detritus[dst] = sensed_detritus[src];
    sensed_water_depth[dst] = sensed_water_depth[src];
    sensed_slope_fwd[dst] = sensed_slope_fwd[src];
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
    sensed_social_ang[dst] = sensed_social_ang[src];
    sensed_social_dist[dst] = sensed_social_dist[src];
    sensed_kin_density[dst] = sensed_kin_density[src];
    sensed_dom_diff[dst] = sensed_dom_diff[src];
    sensed_pack_target_ang[dst] = sensed_pack_target_ang[src];
    sensed_group_alarm[dst] = sensed_group_alarm[src];
    sensed_herd_align_dir[dst] = sensed_herd_align_dir[src];
    sensed_altitude[dst] = sensed_altitude[src];
    sensed_updraft[dst] = sensed_updraft[src];
    sensed_micro_dist[dst] = sensed_micro_dist[src];
    sensed_micro_ang[dst] = sensed_micro_ang[src];
    nearest_micro_idx[dst] = nearest_micro_idx[src];
    sensed_sound_intensity[dst] = sensed_sound_intensity[src];
    sensed_sound_ang[dst] = sensed_sound_ang[src];
    sensed_sound_pitch[dst] = sensed_sound_pitch[src];
    sensed_sound_is_kin[dst] = sensed_sound_is_kin[src];
    sensed_shelter[dst] = sensed_shelter[src];
}

} // namespace cc
