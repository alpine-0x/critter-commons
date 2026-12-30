#include "cc/simulation.hpp"
#include "cc/rng.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cc {

namespace {

constexpr float kRockBarrierHeight = 10.0f;

[[nodiscard]] inline bool blueprint_has_wings(const BodyBlueprint& bp) noexcept {
    const uint32_t n = std::min<uint32_t>(bp.count, kMaxBodySegments);
    for (uint32_t k = 1; k < n; ++k) {
        if (bp.segments[k].type == OrganType::Wing) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline float clamp_finite(float v, float lo, float hi) noexcept {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : 0.0f;
}

[[nodiscard]] inline bool contact_less(const CellContact& a, const CellContact& b) noexcept {
    if (a.other_dense != b.other_dense) {
        return a.other_dense < b.other_dense;
    }
    if (a.cell_a != b.cell_a) {
        return a.cell_a < b.cell_a;
    }
    return a.cell_b < b.cell_b;
}

// Inserts a contact into a fixed-size slot array; if full, retains deepest penetration
// with deterministic tie-breaking on (other_dense, cell_a, cell_b).
void insert_contact(
    CellContact* slots,
    uint32_t& count,
    uint32_t max_slots,
    const CellContact& cand
) noexcept {
    if (count < max_slots) {
        slots[count++] = cand;
        return;
    }
    uint32_t worst = 0;
    for (uint32_t k = 1; k < max_slots; ++k) {
        if (slots[k].penetration < slots[worst].penetration ||
            (slots[k].penetration == slots[worst].penetration &&
             contact_less(slots[worst], slots[k]))) {
            worst = k;
        }
    }
    if (cand.penetration > slots[worst].penetration ||
        (cand.penetration == slots[worst].penetration &&
         contact_less(cand, slots[worst]))) {
        slots[worst] = cand;
    }
}

// Exact deterministic closest points between two 3D line segments [p1, q1] and [p2, q2].
void closest_points_segments_3d(
    Vec3 p1, Vec3 q1,
    Vec3 p2, Vec3 q2,
    Vec3& out_c1, Vec3& out_c2
) noexcept {
    const Vec3 d1 = q1 - p1;
    const Vec3 d2 = q2 - p2;
    const Vec3 r = p1 - p2;
    const float a = d1.dot(d1);
    const float e = d2.dot(d2);
    const float f = d2.dot(r);

    float s = 0.0f;
    float t = 0.0f;
    constexpr float kEps = 1e-8f;

    if (a <= kEps && e <= kEps) {
        out_c1 = p1;
        out_c2 = p2;
        return;
    }
    if (a <= kEps) {
        s = 0.0f;
        t = std::clamp(f / e, 0.0f, 1.0f);
    } else {
        const float c = d1.dot(r);
        if (e <= kEps) {
            t = 0.0f;
            s = std::clamp(-c / a, 0.0f, 1.0f);
        } else {
            const float b = d1.dot(d2);
            const float denom = a * e - b * b;
            if (denom > kEps) {
                s = std::clamp((b * f - c * e) / denom, 0.0f, 1.0f);
            } else {
                s = 0.0f;
            }
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = std::clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = std::clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    out_c1 = p1 + d1 * s;
    out_c2 = p2 + d2 * t;
}

[[nodiscard]] inline float compute_water_blend(float pz, float sea_z, float core_r) noexcept {
    const float sub = sea_z - pz;
    return std::clamp((sub + 0.5f * core_r) / std::max(core_r * 1.5f, 2.0f), 0.0f, 1.0f);
}

[[nodiscard]] float compute_standing_clearance(const BodyBlueprint& bp, const BodyState& body) noexcept {
    const float core_rz = std::max(0.5f, bp.segments[0].radius_y);
    if (bp.count <= 1U) {
        return std::max(0.5f, std::min(body.bounding_radius, std::max(core_rz, bp.segments[0].radius_x)));
    }
    float min_z = -core_rz;
    for (uint32_t k = 0; k < bp.count; ++k) {
        if (!body.is_segment_grown(k)) {
            continue;
        }
        const float sr = segment_bounding_radius(bp.segments[k]);
        min_z = std::min(min_z, body.poses[k].local_joint.z - sr);
        min_z = std::min(min_z, body.poses[k].local_tip.z - sr);
    }
    return std::clamp(-min_z, core_rz, std::max(body.bounding_radius, core_rz));
}

[[nodiscard]] inline Vec3 clamp_vec3_mag(Vec3 v, float max_mag) noexcept {
    const float m2 = v.length_sq();
    if (m2 > max_mag * max_mag && m2 > 1e-12f) {
        return v * (max_mag / std::sqrt(m2));
    }
    return v;
}

} // namespace

Simulation::Simulation(const WorldConfig& config)
    : config_(config)
    , thread_pool_(config.num_threads)
    , pool_(config.max_entities) {
    if (auto err = config_.validate(); err.has_value()) {
        throw std::invalid_argument("Invalid WorldConfig: " + *err);
    }

    init_scratch_buffers();
    spatial_hash_.init(
        config_.world_width,
        config_.world_height,
        config_.spatial_cell_size,
        config_.topology,
        config_.max_entities
    );
    fields_.init(config_, &thread_pool_);
    micro_pool_.init(config_);
    acoustics_.init(config_);
    world_effects_.init(kMaxWorldEffects);
    world_objects_.init(config_);
    {
        Rng micro_rng(derive_seed(config_.seed, 0ULL, 0x4D494352ULL));
        micro_pool_.seed_initial(fields_, config_, micro_rng);
    }
    spawn_initial_population();

    // Build initial spatial index so callers inspecting before first step see valid data.
    const bool strict_det = (config_.determinism_mode == DeterminismMode::StrictBitwise);
    spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count(), &thread_pool_, strict_det);
    if (config_.enable_micro_fauna) {
        micro_pool_.rebuild_spatial_grid(config_, &thread_pool_, strict_det);
    }
    if (config_.enable_social) {
        update_social_groups();
    }
}

Simulation::Simulation(const WorldConfig& config, UninitializedTag)
    : config_(config)
    , thread_pool_(config.num_threads)
    , pool_(config.max_entities) {
    if (auto err = config_.validate(); err.has_value()) {
        throw std::invalid_argument("Invalid WorldConfig: " + *err);
    }
    init_scratch_buffers();
    spatial_hash_.init(
        config_.world_width,
        config_.world_height,
        config_.spatial_cell_size,
        config_.topology,
        config_.max_entities
    );
    micro_pool_.init(config_);
    acoustics_.init(config_);
    world_effects_.init(kMaxWorldEffects);
    world_objects_.init(config_);
}

void Simulation::init_scratch_buffers() {
    contacts_.assign(static_cast<size_t>(config_.max_entities) * kMaxContactsPerEntity, CellContact{});
    contact_counts_.assign(config_.max_entities, 0U);
    body_dirty_.assign(config_.max_entities, 0U);
    mated_this_tick_.assign(config_.max_entities, 0U);
    sep_dx_.assign(config_.max_entities, 0.0f);
    sep_dy_.assign(config_.max_entities, 0.0f);
    sep_dz_.assign(config_.max_entities, 0.0f);
    next_gait_phase_.assign(config_.max_entities, 0.0f);
    cell_occupancy_.assign(
        static_cast<size_t>(config_.grid_width) * static_cast<size_t>(config_.grid_height),
        0U
    );
    pending_births_.reserve(static_cast<size_t>(config_.max_entities) + static_cast<size_t>(config_.max_world_objects));
    social_id_order_.reserve(config_.max_entities);
    social_group_ids_.reserve(config_.max_entities);
    social_group_sizes_.reserve(config_.max_entities);
    social_group_alpha_dense_.reserve(config_.max_entities);
    social_group_alpha_dom_.reserve(config_.max_entities);
    social_group_dim_sum_.reserve(config_.max_entities);
    social_group_has_male_.reserve(config_.max_entities);
    sparred_this_tick_.assign(config_.max_entities, 0U);
    pack_hit_this_tick_.assign(config_.max_entities, 0U);

    const uint32_t workers = std::max(1U, thread_pool_.thread_count());
    tls_pending_births_.resize(workers);
    const uint32_t per_worker_res = std::min<uint32_t>(config_.max_entities, 2048U);
    for (auto& vec : tls_pending_births_) {
        vec.clear();
        vec.reserve(per_worker_res);
    }
    contact_tile_heads_.assign(kMaxContactTiles, EntityHandle::kInvalidSlot);
    contact_entity_next_.assign(config_.max_entities, EntityHandle::kInvalidSlot);
    for (auto& col_vec : active_tiles_by_color_) {
        col_vec.clear();
        col_vec.reserve(kMaxContactTiles / 4U);
    }
    alert_attacker_dense_.assign(config_.max_entities, EntityHandle::kInvalidSlot);
    active_host_latches_.assign(config_.max_entities, 0U);
    active_juveniles_.assign(config_.max_entities, 0U);
    social_near_my_group_.assign(config_.max_entities, 0U);
    social_best_join_gid_.assign(config_.max_entities, 0U);
    social_best_solo_.assign(config_.max_entities, EntityHandle::kInvalidSlot);

    pending_effect_triggers_.clear();
    pending_effect_triggers_.reserve(std::max<uint32_t>(config_.max_entities, 1024U));
    tls_effect_triggers_.resize(workers);
    for (auto& vec : tls_effect_triggers_) {
        vec.clear();
        vec.reserve(per_worker_res);
    }
    tls_egg_raid_alerts_.resize(workers);
    const uint32_t per_worker_raid_res = std::min<uint32_t>(std::max(1U, config_.max_world_objects), 512U);
    for (auto& vec : tls_egg_raid_alerts_) {
        vec.clear();
        vec.reserve(per_worker_raid_res);
    }
}

void Simulation::spawn_initial_population() {
    if (config_.initial_entities == 0U) {
        return;
    }

    Rng rng(derive_seed(config_.seed, 0ULL, 0x1A17ULL));
    const float margin = (config_.topology == Topology::Bounded)
        ? std::min(config_.hex_cell_radius * 3.0f, 0.25f * std::min(config_.world_width, config_.world_height))
        : 0.0f;

    const float sea_z = fields_.effective_sea_level_z();
    const float shore_band = std::max(4.0f, 0.12f * config_.terrain_height_scale);
    const auto& rocks = fields_.rock_mask();
    const auto& elev = fields_.elevation();
    const auto& slopes = fields_.slope();
    const auto& biomes = fields_.biome();
    const auto& base_lights = fields_.base_light();

    std::vector<uint32_t> passable_indices;
    std::vector<uint32_t> water_indices;
    std::vector<uint32_t> shallows_indices;
    std::vector<uint32_t> shore_indices;
    std::vector<uint32_t> land_indices;
    passable_indices.reserve(fields_.passable_cell_count());

    const uint32_t gw = fields_.width();
    const uint32_t gh = fields_.height();
    for (uint32_t idx = 0; idx < fields_.cell_count(); ++idx) {
        if (rocks[idx] != 0U) {
            continue;
        }
        const uint32_t gx = idx % gw;
        const uint32_t gy = idx / gw;
        if (config_.topology == Topology::Bounded &&
            (gx == 0U || gx + 1U >= gw || gy == 0U || gy + 1U >= gh) &&
            gw >= 4U && gh >= 4U) {
            continue;
        }
        passable_indices.push_back(idx);
        const float z = elev[idx];
        if (z < sea_z - 1.0f) {
            water_indices.push_back(idx);
            if (static_cast<BiomeType>(biomes[idx]) == BiomeType::ShallowsReef ||
                base_lights[idx] >= 0.45f) {
                shallows_indices.push_back(idx);
            }
        }
        if (std::abs(z - sea_z) <= shore_band) {
            shore_indices.push_back(idx);
        }
        if (z >= sea_z && slopes[idx] < 0.65f) {
            land_indices.push_back(idx);
        }
    }
    if (passable_indices.empty()) {
        for (uint32_t idx = 0; idx < fields_.cell_count(); ++idx) {
            if (rocks[idx] == 0U) {
                passable_indices.push_back(idx);
            }
        }
    }

    auto pick_from_bucket = [&](const std::vector<uint32_t>& bucket, float& out_x, float& out_y) -> bool {
        const auto& src = !bucket.empty() ? bucket : passable_indices;
        if (src.empty()) {
            return false;
        }
        for (int attempt = 0; attempt < 24; ++attempt) {
            const uint32_t chosen = src[rng.range_u32(static_cast<uint32_t>(src.size()))];
            const uint32_t gx = chosen % gw;
            const uint32_t gy = chosen / gw;
            const float cx = std::clamp(
                (static_cast<float>(gx) + rng.uniform_f32(0.18f, 0.82f)) * fields_.cell_width(),
                margin, config_.world_width - margin
            );
            const float cy = std::clamp(
                (static_cast<float>(gy) + rng.uniform_f32(0.18f, 0.82f)) * fields_.cell_height(),
                margin, config_.world_height - margin
            );
            if (!fields_.is_rock_at(cx, cy)) {
                out_x = cx;
                out_y = cy;
                return true;
            }
        }
        const uint32_t chosen = src[rng.range_u32(static_cast<uint32_t>(src.size()))];
        const uint32_t gx = chosen % gw;
        const uint32_t gy = chosen / gw;
        out_x = (static_cast<float>(gx) + 0.5f) * fields_.cell_width();
        out_y = (static_cast<float>(gy) + 0.5f) * fields_.cell_height();
        return true;
    };

    std::array<Genome, kArchetypeCount> archetypes{};
    for (uint32_t a = 0; a < kArchetypeCount; ++a) {
        archetypes[a] = make_archetype_genome(a);
    }
    const Genome aquatic_seed = make_aquatic_origin_seed_genome();
    const bool is_aquatic_origin = (config_.start_origin == StartOrigin::AquaticOrigin);

    struct SeedCluster {
        float x = 0.0f;
        float y = 0.0f;
        uint32_t remaining = 0U;
    };
    std::array<SeedCluster, kArchetypeCount> seed_clusters{};
    std::array<uint32_t, kArchetypeCount> sex_counters{};

    for (uint32_t i = 0; i < config_.initial_entities; ++i) {
        uint32_t arch_idx = 0;
        if (!is_aquatic_origin) {
            // Bottom-heavy 14-archetype multi-habitat trophic pyramid:
            // 20% producers (Kelp + CanopyFlora), 48% grazers/omnivores/flyers/hoppers,
            // 10% scavengers, 22% predators & parasites across water, land, and air.
            const uint32_t roll = rng.range_u32(100U);
            if (roll < 11U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::AquaticGrazer);
            } else if (roll < 22U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::KelpAutotroph);
            } else if (roll < 31U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::CanopyFlora);
            } else if (roll < 42U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::QuadrupedGrazer);
            } else if (roll < 49U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::AmphibiousCrawler);
            } else if (roll < 56U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::SkyGlider);
            } else if (roll < 63U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::HoverInsect);
            } else if (roll < 68U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::SaltatorialHopper);
            } else if (roll < 78U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::ArmoredScavenger);
            } else if (roll < 83U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::AquaticHunter);
            } else if (roll < 88U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::RaptorialPredator);
            } else if (roll < 92U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::AerialRaptor);
            } else if (roll < 96U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::AbyssalSerpent);
            } else {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::CoastalParasite);
            }
        }

        const Genome& chosen_g = is_aquatic_origin ? aquatic_seed : archetypes[arch_idx];
        const float at = chosen_g.traits.aquatic_terrestrial;

        float px = rng.uniform_f32(margin, config_.world_width - margin);
        float py = rng.uniform_f32(margin, config_.world_height - margin);
        const auto& sunlit_water = !shallows_indices.empty() ? shallows_indices : water_indices;

        bool placed_in_cluster = false;
        if (!is_aquatic_origin && config_.enable_social && chosen_g.traits.sociability >= 0.45f) {
            SeedCluster& cl = seed_clusters[arch_idx];
            if (cl.remaining > 0U) {
                const float jitter_r = std::min(36.0f, 0.35f * config_.social_radius);
                for (int attempt = 0; attempt < 8; ++attempt) {
                    const float ca = rng.uniform_f32(-kPi, kPi);
                    const float cd = rng.uniform_f32(8.0f, std::max(10.0f, jitter_r));
                    const float raw_x = cl.x + std::cos(ca) * cd;
                    const float raw_y = cl.y + std::sin(ca) * cd;
                    if (config_.topology == Topology::Bounded &&
                        (raw_x < margin || raw_x > config_.world_width - margin ||
                         raw_y < margin || raw_y > config_.world_height - margin)) {
                        continue;
                    }
                    const float cx = apply_topology_coord(raw_x, config_.world_width, config_.topology);
                    const float cy = apply_topology_coord(raw_y, config_.world_height, config_.topology);
                    if (fields_.is_rock_at(cx, cy)) {
                        continue;
                    }
                    const float wd = sea_z - fields_.sample_height(cx, cy);
                    const bool habitat_ok = (at < 0.30f) ? (wd > 1.0f) : ((at > 0.65f) ? (wd <= 1.0f) : true);
                    if (habitat_ok) {
                        px = cx;
                        py = cy;
                        --cl.remaining;
                        placed_in_cluster = true;
                        break;
                    }
                }
            }
        }

        if (!placed_in_cluster) {
            if (is_aquatic_origin) {
                (void)pick_from_bucket(rng.chance(0.75f) ? sunlit_water : water_indices, px, py);
            } else if (arch_idx == static_cast<uint32_t>(ArchetypeKind::KelpAutotroph)) {
                (void)pick_from_bucket(sunlit_water, px, py);
            } else if (arch_idx == static_cast<uint32_t>(ArchetypeKind::AquaticGrazer)) {
                (void)pick_from_bucket(rng.chance(0.75f) ? sunlit_water : water_indices, px, py);
            } else if (at < 0.30f) {
                (void)pick_from_bucket(rng.chance(0.50f) ? sunlit_water : water_indices, px, py);
            } else if (at <= 0.65f) {
                (void)pick_from_bucket(shore_indices, px, py);
            } else {
                (void)pick_from_bucket(land_indices, px, py);
            }
            if (!is_aquatic_origin && config_.enable_social && chosen_g.traits.sociability >= 0.45f) {
                seed_clusters[arch_idx] = SeedCluster{px, py, 2U + rng.range_u32(4U)};
            }
        }

        const float ang = rng.uniform_f32(-kPi, kPi);
        const bool is_winged = blueprint_has_wings(chosen_g.blueprint);
        const float init_speed = is_winged ? rng.uniform_f32(14.0f, 24.0f) : rng.uniform_f32(2.0f, 12.0f);
        const float terr_z = fields_.sample_height(px, py);
        const float water_depth = sea_z - terr_z;
        float pz = terr_z;
        if (is_winged) {
            pz = std::max(terr_z, sea_z) + rng.uniform_f32(18.0f, 36.0f);
        } else if (water_depth > 4.0f && (is_aquatic_origin || at < 0.45f)) {
            if (!is_aquatic_origin && arch_idx == static_cast<uint32_t>(ArchetypeKind::KelpAutotroph)) {
                pz = terr_z + std::min(3.5f, 0.35f * water_depth);
            } else {
                pz = terr_z + rng.uniform_f32(0.25f, 0.78f) * water_depth;
            }
        }

        EntitySpawnDesc desc{};
        desc.x = px;
        desc.y = py;
        desc.z = pz;
        desc.yaw = ang;
        desc.vx = std::cos(ang) * init_speed;
        desc.vy = std::sin(ang) * init_speed;
        desc.vz = 0.0f;
        desc.omega_yaw = rng.uniform_f32(-0.3f, 0.3f);
        desc.gait_phase = rng.uniform_f32(-kPi, kPi);
        desc.species_id = is_aquatic_origin ? 1U : (arch_idx + 1U);
        desc.use_blueprint = true;
        desc.blueprint = chosen_g.blueprint;
        desc.use_brain = true;
        desc.brain = chosen_g.brain;
        desc.generation = 0U;
        desc.initial_grown_segments = is_winged
            ? static_cast<uint32_t>(desc.blueprint.count)
            : std::clamp<uint32_t>(
                (desc.blueprint.count + 1U) / 2U + rng.range_u32(3U),
                2U,
                desc.blueprint.count
            );
        desc.drag_scale = config_.linear_drag;
        desc.use_traits_color = true;
        desc.initial_energy_ratio = rng.uniform_f32(0.48f, 0.82f);
        desc.biomass = 0.0f;

        PhysiologyTraits tr = chosen_g.traits;
        tr.temp_preference = fields_.sample_temperature(px, py) + rng.uniform_f32(-3.0f, 3.0f);
        tr.mating_preference = rng.uniform_f32(0.35f, 0.75f);
        tr.mutation_rate = rng.uniform_f32(0.05f, 0.12f);
        tr.base_r = std::clamp(tr.base_r + rng.uniform_f32(-0.08f, 0.08f), 0.0f, 1.0f);
        tr.base_g = std::clamp(tr.base_g + rng.uniform_f32(-0.08f, 0.08f), 0.0f, 1.0f);
        tr.base_b = std::clamp(tr.base_b + rng.uniform_f32(-0.08f, 0.08f), 0.0f, 1.0f);
        desc.traits = sanitize_traits(tr);

        if (desc.traits.sexual_dimorphism < 0.25f) {
            desc.sex = BiologicalSex::Hermaphrodite;
        } else {
            const uint32_t sc = sex_counters[arch_idx]++;
            desc.sex = ((sc & 1U) == 0U) ? BiologicalSex::Male : BiologicalSex::Female;
        }

        (void)spawn_entity(desc);
    }
}

EntityHandle Simulation::spawn_entity(EntitySpawnDesc desc) {
    desc.x = apply_topology_coord(desc.x, config_.world_width, config_.topology);
    desc.y = apply_topology_coord(desc.y, config_.world_height, config_.topology);
    const EntityHandle h = pool_.spawn(desc);
    if (h.is_valid()) {
        ++total_spawns_;
        const uint32_t idx = pool_.resolve_dense(h);
        if (idx != EntityHandle::kInvalidSlot) {
            const float terr_z = fields_.sample_height(pool_.x[idx], pool_.y[idx]);
            const float clearance = compute_standing_clearance(pool_.blueprint[idx], pool_.body[idx]);
            if (pool_.z[idx] < terr_z + clearance) {
                pool_.z[idx] = terr_z + clearance;
            }
            sync_entity_poses(idx);
            pool_.dominance_score[idx] = compute_entity_dominance(idx);

            const Genome g = extract_genome(idx);
            const uint32_t sid = phylogeny_.ensure_species_registered(
                pool_.species_id[idx], g, pool_.id[idx], tick_
            );
            pool_.species_id[idx] = sid;
            phylogeny_.on_entity_spawned(sid, pool_.generation[idx], tick_);
        }
    }
    return h;
}

Genome Simulation::extract_genome(uint32_t dense_idx) const noexcept {
    Genome g{};
    if (dense_idx < pool_.count()) {
        g.blueprint = pool_.blueprint[dense_idx];
        g.traits = pool_.traits[dense_idx];
        g.brain = pool_.brain[dense_idx];
    }
    return g;
}

void Simulation::sync_entity_poses(uint32_t i) noexcept {
    const BodyBlueprint& bp = pool_.blueprint[i];
    BodyState& b = pool_.body[i];
    const float core_r = std::max(0.5f, segment_bounding_radius(bp.segments[0]));
    const float wb = compute_water_blend(pool_.z[i], fields_.effective_sea_level_z(), core_r);
    const uint8_t flags = pool_.flags[i];
    const bool is_spore = (flags & kEntityFlagSpore) != 0U;
    const bool dormant = (flags & kEntityFlagDormant) != 0U;
    const bool manual_c = (flags & kEntityFlagManualControl) != 0U;
    const ActuatorState& act = pool_.actuators[i];
    const float raw_d = (std::abs(act.gait_drive) > 1e-6f || !manual_c) ? act.gait_drive : act.thrust;
    const float fin_d = (is_spore || dormant) ? 0.0f : clamp_finite(raw_d, -1.0f, 1.0f);
    const float fin_t = (is_spore || dormant) ? 0.0f : clamp_finite(act.turn, -1.0f, 1.0f);
    const float fin_p = (is_spore || dormant) ? 0.0f : clamp_finite(act.pitch_jump, -1.0f, 1.0f);
    const float fin_l = (is_spore || dormant) ? 0.0f : clamp_finite(act.limb_action, -1.0f, 1.0f);
    evaluate_segment_poses(
        b, bp,
        {pool_.x[i], pool_.y[i], pool_.z[i]},
        Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]),
        pool_.gait_phase[i],
        fin_d, fin_t, fin_p, fin_l, wb, 0.0f
    );
}

float Simulation::compute_forward_slope(
    float px,
    float py,
    float pz,
    float core_rz,
    float cos_a,
    float sin_a,
    float look_ahead,
    uint8_t touched_rock
) const noexcept {
    if (touched_rock != 0U) {
        return 1.0f;
    }
    const float probe_x = px + cos_a * look_ahead;
    const float probe_y = py + sin_a * look_ahead;
    const bool wall_ahead = (config_.topology == Topology::Bounded) &&
        (probe_x < 0.0f || probe_x >= config_.world_width ||
         probe_y < 0.0f || probe_y >= config_.world_height);
    if (wall_ahead) {
        return 1.0f;
    }
    const float h_here = fields_.sample_height(px, py);
    const float h_ahead = fields_.sample_height(probe_x, probe_y);
    const bool overflying_rock = (pz - core_rz) > (h_ahead + kRockBarrierHeight);
    if (!overflying_rock && fields_.is_rock_at(probe_x, probe_y)) {
        return 1.0f;
    }
    if (overflying_rock && (pz - core_rz) > (std::max(h_here, h_ahead) + kRockBarrierHeight)) {
        return 0.0f;
    }
    return std::clamp((h_ahead - h_here) / std::max(look_ahead, 1.0f), -2.0f, 2.0f);
}

std::array<float, kBrainSensorCount> Simulation::build_sensor_inputs(
    uint32_t i,
    float cos_a,
    float sin_a
) const noexcept {
    std::array<float, kBrainSensorCount> s{};
    const PhysiologyTraits& tr = pool_.traits[i];
    const MultiVisionReading& mv = pool_.vision[i];
    const auto& pgrad = pool_.sensed_pheromone_grad[i];

    // Forward unit vector: (cos_a, sin_a); Left unit vector: (-sin_a, cos_a).
    const float lx_u = -sin_a;
    const float ly_u = cos_a;

    s[S_ENERGY] = pool_.energy[i] / std::max(pool_.max_energy[i], 1e-4f);
    s[S_HP] = pool_.hp[i] / std::max(pool_.max_hp[i], 1e-4f);
    s[S_OXYGEN] = pool_.oxygen[i];
    s[S_HYDRATION] = pool_.hydration[i];
    s[S_TOXIN] = std::min(2.0f, pool_.toxin_load[i] * 0.05f);
    s[S_SUN] = pool_.sensed_sunlight[i];
    s[S_TEMP_DIFF] = std::clamp((pool_.sensed_temperature[i] - tr.temp_preference) * 0.05f, -1.0f, 1.0f);
    s[S_NUTRIENT] = pool_.sensed_nutrient[i];
    s[S_PLANT] = pool_.sensed_plant[i];
    s[S_DETRITUS] = pool_.sensed_detritus[i];

    s[S_WATER_DEPTH] = pool_.sensed_water_depth[i];
    s[S_SLOPE_FWD] = pool_.sensed_slope_fwd[i];
    s[S_PITCH] = pool_.pitch[i];
    s[S_LIMB_CONTACT] = pool_.limb_contact_frac[i];

    const float fx = pool_.sensed_flow_x[i];
    const float fy = pool_.sensed_flow_y[i];
    s[S_FLOW_FWD] = (fx * cos_a + fy * sin_a) * 0.05f;
    s[S_FLOW_LAT] = (fx * lx_u + fy * ly_u) * 0.05f;

    s[S_PHERO0] = pool_.sensed_pheromone_0[i];
    s[S_PHERO1] = pool_.sensed_pheromone_1[i];
    s[S_PHERO2] = pool_.sensed_pheromone_2[i];
    s[S_P0_LAT] = pgrad[0].x * lx_u + pgrad[0].y * ly_u;
    s[S_P1_LAT] = pgrad[1].x * lx_u + pgrad[1].y * ly_u;

    s[S_TOUCH_ENT] = (pool_.touched_entity[i] != 0U) ? 1.0f : 0.0f;
    s[S_LATCH] = (pool_.latch_type[i] != LatchType::None) ? 1.0f : 0.0f;

    const float clk = static_cast<float>(pool_.age_ticks[i]) * 0.05f;
    s[S_CLOCK_SIN] = std::sin(clk);
    s[S_CLOCK_COS] = std::cos(clk);

    s[S_SOCIAL_ANG] = pool_.sensed_social_ang[i];
    s[S_SOCIAL_DIST] = pool_.sensed_social_dist[i];
    s[S_KIN_DENSITY] = pool_.sensed_kin_density[i];
    s[S_DOM_DIFF] = pool_.sensed_dom_diff[i];
    s[S_PACK_TGT_ANG] = pool_.sensed_pack_target_ang[i];
    s[S_ALARM] = std::max(pool_.alarm_level[i], pool_.sensed_group_alarm[i]);
    s[S_SOCIAL_ROLE] = static_cast<float>(pool_.social_role[i]) * 0.25f;
    s[S_ALTITUDE] = pool_.sensed_altitude[i];
    s[S_UPDRAFT] = pool_.sensed_updraft[i];
    s[S_MICRO_DIST] = (pool_.sensed_micro_dist[i] < 0.999f)
        ? std::clamp(1.0f - pool_.sensed_micro_dist[i], 0.0f, 1.0f)
        : 0.0f;
    s[S_MICRO_ANG] = pool_.sensed_micro_ang[i];

    // 3-Slot 3D Vision
    const float self_dom = pool_.dominance_score[i];
    const VisionReading& vt = mv.threat_or_prey;
    if (vt.target_class != VisionTargetClass::None) {
        s[S_THREAT_DIST] = std::clamp(1.0f - vt.distance, 0.05f, 1.0f);
        s[S_THREAT_ANG] = vt.rel_angle / kPi;
        s[S_THREAT_PITCH] = vt.rel_pitch / (0.5f * kPi);
        s[S_THREAT_R] = vt.color_r;
        s[S_THREAT_G] = vt.color_g;
        s[S_THREAT_B] = vt.color_b;
        s[S_THREAT_CONTRAST] = vt.contrast;
        s[S_THREAT_DOM] = std::tanh((vt.target_dominance - self_dom) * 0.25f);
    }

    const VisionReading& vm = mv.kin_or_mate;
    if (vm.target_class != VisionTargetClass::None) {
        s[S_MATE_DIST] = std::clamp(1.0f - vm.distance, 0.05f, 1.0f);
        s[S_MATE_ANG] = vm.rel_angle / kPi;
        s[S_MATE_DOM] = std::tanh((vm.target_dominance - self_dom) * 0.25f);
        float rel_v = 0.33f;
        if (vm.social_rel == VisionSocialRelation::Groupmate) rel_v = 0.67f;
        else if (vm.social_rel == VisionSocialRelation::Alpha) rel_v = 1.0f;
        s[S_MATE_REL] = rel_v;
    }

    const VisionReading& vo = mv.food_or_hazard;
    if (vo.target_class != VisionTargetClass::None) {
        s[S_OBJ_DIST] = std::clamp(1.0f - vo.distance, 0.05f, 1.0f);
        s[S_OBJ_ANG] = vo.rel_angle / kPi;
        s[S_OBJ_PITCH] = vo.rel_pitch / (0.5f * kPi);
        s[S_OBJ_CLASS] = (vo.target_class == VisionTargetClass::Food) ? 1.0f : -1.0f;
    }

    // Acoustics & Proprioception
    s[S_SOUND_INTENSITY] = pool_.sensed_sound_intensity[i];
    s[S_SOUND_ANG] = pool_.sensed_sound_ang[i];
    s[S_SOUND_PITCH] = pool_.sensed_sound_pitch[i];
    s[S_SOUND_IS_KIN] = pool_.sensed_sound_is_kin[i];

    const float spd = std::sqrt(
        pool_.vx[i] * pool_.vx[i] + pool_.vy[i] * pool_.vy[i] + pool_.vz[i] * pool_.vz[i]
    );
    s[S_SPEED] = std::tanh(spd / 25.0f);
    s[S_SHELTER] = pool_.sensed_shelter[i];
    const float mat_ticks = static_cast<float>(std::max<uint32_t>(config_.juvenile_bond_max_age_ticks, 1U));
    s[S_AGE_NORM] = std::clamp(static_cast<float>(pool_.age_ticks[i]) / mat_ticks, 0.0f, 1.0f);
    return s;
}

BrainDriveContext Simulation::build_drive_context(
    uint32_t i,
    const std::array<float, kBrainSensorCount>& s
) const noexcept {
    const PhysiologyTraits& tr = pool_.traits[i];
    BrainDriveContext ctx{};
    ctx.energy_frac = s[S_ENERGY];
    ctx.hp_frac = s[S_HP];
    ctx.toxin_norm = s[S_TOXIN];
    ctx.alarm = s[S_ALARM];
    ctx.threat_prox = s[S_THREAT_DIST];
    ctx.threat_dom = s[S_THREAT_DOM];
    ctx.kin_density = s[S_KIN_DENSITY];
    ctx.sociability = tr.sociability;
    ctx.repro_energy_ratio = tr.repro_energy_ratio;
    ctx.oxygen = s[S_OXYGEN];
    ctx.hydration = s[S_HYDRATION];
    ctx.sunlight = s[S_SUN];
    ctx.speed_norm = s[S_SPEED];
    ctx.repro_ready = (pool_.age_ticks[i] >= config_.repro_min_age_ticks) &&
                      (pool_.repro_cooldown[i] == 0U);
    ctx.is_herbivore = (tr.diet < 0.45f);
    return ctx;
}

float Simulation::compute_entity_dominance(uint32_t i) const noexcept {
    if (i >= pool_.count()) {
        return 0.0f;
    }
    const auto& tc = pool_.body[i].type_counts;
    const float wep =
        static_cast<float>(tc[static_cast<uint8_t>(OrganType::Spike)]) +
        0.50f * static_cast<float>(tc[static_cast<uint8_t>(OrganType::Venom)]) +
        0.35f * static_cast<float>(tc[static_cast<uint8_t>(OrganType::Mouth)]);
    const float arm =
        static_cast<float>(tc[static_cast<uint8_t>(OrganType::Armor)]) +
        0.25f * static_cast<float>(tc[static_cast<uint8_t>(OrganType::Grip)]);
    const float hp_frac = pool_.hp[i] / std::max(pool_.max_hp[i], 1e-4f);
    const bool mature =
        (pool_.social_role[i] != SocialRole::Juvenile) &&
        (pool_.age_ticks[i] >= config_.repro_min_age_ticks ||
         pool_.body[i].grown_count >= std::max<uint8_t>(2U, static_cast<uint8_t>(pool_.blueprint[i].count / 2U)));
    const PhysiologyTraits& tr = pool_.traits[i];
    const float base = compute_intrinsic_dominance(
        pool_.mass[i], wep, arm, hp_frac, mature, pool_.sex[i], tr.dominance_drive, tr.sexual_dimorphism
    );
    return std::max(0.0f, base + pool_.dominance_elo[i]);
}

float Simulation::compute_suitor_courtship_score(uint32_t chooser, uint32_t suitor) const noexcept {
    const PhysiologyTraits& tr_c = pool_.traits[chooser];
    const PhysiologyTraits& tr_s = pool_.traits[suitor];

    float w_orn = tr_c.mate_pref_ornament;
    float w_song = tr_c.mate_pref_song;
    float w_dom = tr_c.mate_pref_dominance;
    const float w_sum = w_orn + w_song + w_dom;
    if (w_sum > 1e-4f) {
        const float inv = 1.0f / w_sum;
        w_orn *= inv;
        w_song *= inv;
        w_dom *= inv;
    } else {
        w_orn = 1.0f / 3.0f;
        w_song = 1.0f / 3.0f;
        w_dom = 1.0f / 3.0f;
    }

    // 1. Visual ornament score (active Crest flare, glow & pattern display + modest passive morphology).
    // Strictly visual — vocal song score is evaluated independently on channel 2.
    const uint8_t crest_cnt = pool_.body[suitor].type_counts[static_cast<uint8_t>(OrganType::Crest)];
    const bool has_crest = crest_cnt > 0U;
    const float disp_now = std::max(
        pool_.display_cached[suitor],
        clamp_finite(pool_.actuators[suitor].display, 0.0f, 1.0f)
    );
    const float glow_now = std::max(
        pool_.glow_cached[suitor],
        clamp_finite(pool_.actuators[suitor].color_glow, 0.0f, 1.0f)
    );
    const float court_now = clamp_finite(pool_.actuators[suitor].court, 0.0f, 1.0f);
    const float disp_effort = std::max(disp_now, court_now);
    const float crest_scale = has_crest
        ? (0.75f + 0.25f * std::min<float>(static_cast<float>(crest_cnt), 3.0f))
        : 0.0f;
    const float active_crest = has_crest
        ? std::min(1.0f, disp_effort * crest_scale)
        : (0.35f * disp_effort);
    const float glow_sig = glow_now * (0.55f + 0.45f * tr_s.pattern_contrast);
    const float pat_active = (tr_s.pattern_type != 0U)
        ? (0.18f * tr_s.pattern_contrast * std::max(disp_effort, glow_now))
        : 0.0f;
    const float live_active_orn = std::clamp(
        0.62f * active_crest + 0.35f * glow_sig + pat_active,
        0.0f, 1.0f
    );
    const float active_orn = std::clamp(
        std::max(pool_.courtship_display_score[suitor], live_active_orn),
        0.0f, 1.0f
    );
    const float passive_orn = std::clamp(
        (has_crest ? 0.18f : 0.0f) + 0.14f * tr_s.pattern_contrast,
        0.0f, 0.32f
    );
    const float orn_score = std::clamp(passive_orn + (1.0f - passive_orn) * active_orn, 0.0f, 1.0f);

    // 2. Vocal song score (recent VocalSac courtship calls).
    const float song_score = std::clamp(pool_.courtship_song_score[suitor], 0.0f, 1.0f);

    // 3. Dominance & vigor score.
    const float raw_dom = std::atomic_ref<const float>(pool_.dominance_score[suitor]).load(std::memory_order_relaxed);
    const float eff_dom = (raw_dom > 1e-4f) ? raw_dom : compute_entity_dominance(suitor);
    const float hp_frac = std::clamp(pool_.hp[suitor] / std::max(pool_.max_hp[suitor], 1e-4f), 0.0f, 1.0f);
    const float dom_score = std::clamp(0.65f * (eff_dom / (eff_dom + 3.0f)) + 0.35f * hp_frac, 0.0f, 1.0f);

    return std::clamp(w_orn * orn_score + w_song * song_score + w_dom * dom_score, 0.0f, 1.0f);
}

bool Simulation::evaluate_mate_choice(uint32_t i, uint32_t j, bool& out_is_courtship) const noexcept {
    out_is_courtship = false;
    const BiologicalSex sex_i = pool_.sex[i];
    const BiologicalSex sex_j = pool_.sex[j];
    const float sel_i = pool_.traits[i].mate_selectivity;
    const float sel_j = pool_.traits[j].mate_selectivity;

    auto active_court_signal = [&](uint32_t idx) noexcept {
        return std::max({
            pool_.courtship_display_score[idx],
            pool_.courtship_song_score[idx],
            clamp_finite(pool_.actuators[idx].court, 0.0f, 1.0f),
            clamp_finite(pool_.actuators[idx].display, 0.0f, 1.0f)
        });
    };

    if (sex_i == BiologicalSex::Female && sex_j == BiologicalSex::Male) {
        const float score = compute_suitor_courtship_score(i, j);
        if (score + 1e-5f < sel_i) {
            return false;
        }
        out_is_courtship = (sel_i >= 0.20f) || (active_court_signal(j) >= 0.20f);
        return true;
    }
    if (sex_j == BiologicalSex::Female && sex_i == BiologicalSex::Male) {
        const float score = compute_suitor_courtship_score(j, i);
        if (score + 1e-5f < sel_j) {
            return false;
        }
        out_is_courtship = (sel_j >= 0.20f) || (active_court_signal(i) >= 0.20f);
        return true;
    }

    // Hermaphrodite / symmetric pairs: both mates evaluate each other against their own selectivity.
    const float score_j = compute_suitor_courtship_score(i, j);
    if (score_j + 1e-5f < sel_i) {
        return false;
    }
    const float score_i = compute_suitor_courtship_score(j, i);
    if (score_i + 1e-5f < sel_j) {
        return false;
    }
    out_is_courtship = (std::max(sel_i, sel_j) >= 0.20f) ||
                       (std::max(active_court_signal(i), active_court_signal(j)) >= 0.20f);
    return true;
}

bool Simulation::try_symbiotic_cleaning(uint32_t cleaner, uint32_t host, float dt) noexcept {
    if (!config_.enable_ecology || cleaner == host) {
        return false;
    }
    if ((pool_.flags[cleaner] & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) != 0U ||
        (pool_.flags[host] & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) != 0U) {
        return false;
    }
    if (pool_.body[cleaner].segment_hp[0] <= 0.0f || pool_.body[host].segment_hp[0] <= 0.0f) {
        return false;
    }
    // Cleaner must be smaller than host, willing to care/groom (O_SHARE_CARE > 0.5), and low-aggression.
    if (pool_.mass[cleaner] > pool_.mass[host] * 0.85f) {
        return false;
    }
    const ActuatorState& c_act = pool_.actuators[cleaner];
    if (clamp_finite(c_act.share_care, 0.0f, 1.0f) <= 0.50f) {
        return false;
    }
    const bool trying_parasite_latch =
        EntityPool::mask_has_organ(pool_.organ_mask[cleaner], OrganType::Grip) &&
        (clamp_finite(c_act.latch, 0.0f, 1.0f) > 0.50f);
    const bool low_aggression =
        !trying_parasite_latch &&
        (pool_.traits[cleaner].diet <= 0.60f) &&
        (clamp_finite(c_act.dominance_act, 0.0f, 1.0f) <= 0.50f) &&
        (clamp_finite(c_act.venom, 0.0f, 1.0f) <= 0.50f) &&
        (clamp_finite(c_act.limb_action, 0.0f, 1.0f) <= 0.50f) &&
        (clamp_finite(c_act.shock, 0.0f, 1.0f) <= 0.50f) &&
        (clamp_finite(c_act.launch, 0.0f, 1.0f) <= 0.50f);
    if (!low_aggression) {
        return false;
    }
    if (pool_.toxin_load[host] <= 0.05f) {
        return false;
    }

    // Symbiotic grooming: clear toxin load from the host & grant small bounded metabolic ATP reward
    // without creating/destroying matter, harming the host, or triggering host retaliation.
    constexpr float kCleanerToxinClearRate = 6.0f; // Toxin units/sec
    constexpr float kCleanerAtpPerToxin = 0.55f;   // Bounded metabolic ATP gain per cleared toxin unit
    const float cleared = std::min(pool_.toxin_load[host], kCleanerToxinClearRate * dt);
    if (cleared <= 1e-6f) {
        return false;
    }
    pool_.toxin_load[host] = std::max(0.0f, pool_.toxin_load[host] - cleared);
    const float atp_reward = cleared * kCleanerAtpPerToxin;
    pool_.energy[cleaner] = std::min(pool_.max_energy[cleaner], pool_.energy[cleaner] + atp_reward);

    // Soothe host & clear any retaliatory pack target lock on the helpful cleaner.
    pool_.alarm_level[host] = std::max(0.0f, pool_.alarm_level[host] * 0.90f);
    if (pool_.pack_target[host] == pool_.handle_at(cleaner)) {
        pool_.pack_target[host] = kInvalidHandle;
        pool_.pack_target_timer[host] = 0U;
    }
    return true;
}

void Simulation::update_entity_courtship_scores(uint32_t i, float dt, bool active) noexcept {
    float song = pool_.courtship_song_score[i] * std::exp(-0.22f * dt);
    if (song < 1e-4f) {
        song = 0.0f;
    }
    pool_.courtship_song_score[i] = std::min(1.0f, song);

    float disp_score = pool_.courtship_display_score[i] * std::exp(-0.30f * dt);
    if (active) {
        const ActuatorState& act = pool_.actuators[i];
        const PhysiologyTraits& tr = pool_.traits[i];
        const uint8_t crest_cnt = pool_.body[i].type_counts[static_cast<uint8_t>(OrganType::Crest)];
        const float disp = clamp_finite(act.display, 0.0f, 1.0f);
        const float glow = clamp_finite(act.color_glow, 0.0f, 1.0f);
        const float court_drv = clamp_finite(act.court, 0.0f, 1.0f);
        const float disp_effort = std::max(disp, court_drv);
        const float crest_scale = (crest_cnt > 0U)
            ? (0.75f + 0.25f * std::min<float>(static_cast<float>(crest_cnt), 3.0f))
            : 0.0f;
        const float crest_sig = (crest_cnt > 0U)
            ? std::min(1.0f, disp_effort * crest_scale)
            : (0.35f * disp_effort);
        const float glow_sig = glow * (0.55f + 0.45f * tr.pattern_contrast);
        const float pat_sig = (tr.pattern_type != 0U)
            ? (0.18f * tr.pattern_contrast * std::max(disp_effort, glow))
            : 0.0f;
        const float inst_orn = std::clamp(0.62f * crest_sig + 0.35f * glow_sig + pat_sig, 0.0f, 1.0f);
        disp_score = std::max(disp_score, inst_orn);
    }
    pool_.courtship_display_score[i] = (disp_score < 1e-4f) ? 0.0f : std::min(1.0f, disp_score);
}

void Simulation::apply_juvenile_social_learning(uint32_t child, uint32_t count, float dt) noexcept {
    if (!config_.enable_social || child >= count) {
        return;
    }
    if ((pool_.flags[child] & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) != 0U) {
        return;
    }
    const BrainGenome& c_brain = pool_.brain[child];
    const uint32_t c_n = std::min<uint32_t>(c_brain.synapse_count, kMaxBrainSynapses);
    if (c_n == 0U || (c_brain.caches_valid && c_brain.plastic_syn_count == 0U)) {
        return;
    }

    const float imitate_lim = 0.40f * config_.social_radius;
    const float imitate_lim_sq = imitate_lim * imitate_lim;
    auto is_valid_mentor = [&](uint32_t m) noexcept -> bool {
        if (m == EntityHandle::kInvalidSlot || m == child || m >= count) {
            return false;
        }
        if ((pool_.flags[m] & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) != 0U) {
            return false;
        }
        const BrainGenome& mb = pool_.brain[m];
        if (mb.synapse_count == 0U || (mb.caches_valid && mb.plastic_syn_count == 0U)) {
            return false;
        }
        const Vec2 dm = shortest_delta_vec(
            {pool_.x[child], pool_.y[child]},
            {pool_.x[m], pool_.y[m]},
            config_.world_width, config_.world_height, config_.topology
        );
        return dm.length_sq() <= imitate_lim_sq;
    };

    uint32_t mentor = pool_.resolve_dense(pool_.family_parent[child]);
    if (!is_valid_mentor(mentor)) {
        mentor = (pool_.group_id[child] != 0U)
            ? pool_.resolve_dense(pool_.group_alpha[child])
            : EntityHandle::kInvalidSlot;
        if (!is_valid_mentor(mentor)) {
            return;
        }
    }

    const BrainGenome& m_brain = pool_.brain[mentor];
    const BrainRuntimeState& m_state = pool_.brain_state[mentor];
    BrainRuntimeState& c_state = pool_.brain_state[child];
    const uint32_t m_n = std::min<uint32_t>(m_brain.synapse_count, kMaxBrainSynapses);

    uint32_t ci = c_brain.caches_valid ? std::min<uint32_t>(c_brain.plastic_syn_begin, c_n) : 0U;
    const uint32_t c_end = c_brain.caches_valid ? std::min<uint32_t>(c_brain.plastic_syn_end, c_n) : c_n;
    uint32_t mi = m_brain.caches_valid ? std::min<uint32_t>(m_brain.plastic_syn_begin, m_n) : 0U;
    const uint32_t m_end = m_brain.caches_valid ? std::min<uint32_t>(m_brain.plastic_syn_end, m_n) : m_n;

    const uint32_t c_active_h = std::clamp<uint32_t>(c_brain.active_hidden, kMinActiveHidden, kMaxActiveHidden);
    const uint32_t m_active_h = std::clamp<uint32_t>(m_brain.active_hidden, kMinActiveHidden, kMaxActiveHidden);
    auto synapse_touches_inactive_hidden = [](const BrainSynapse& s, uint32_t active_h) noexcept -> bool {
        if (s.src >= kBrainHiddenBase && (s.src - kBrainHiddenBase) >= active_h) {
            return true;
        }
        if (s.dst >= kBrainHiddenBase && s.dst < kBrainOutputBase && (s.dst - kBrainHiddenBase) >= active_h) {
            return true;
        }
        return false;
    };

    constexpr float kGammaImitate = 1.25f;
    const float step_alpha = std::min(1.0f, kGammaImitate * dt);
    bool learned_any = false;

    while (ci < c_end && mi < m_end) {
        const BrainSynapse& cs = c_brain.synapses[ci];
        if (!synapse_enabled(cs) || cs.plastic_q == 0 || synapse_touches_inactive_hidden(cs, c_active_h)) {
            ++ci;
            continue;
        }
        const BrainSynapse& ms = m_brain.synapses[mi];
        if (!synapse_enabled(ms) || ms.plastic_q == 0 || synapse_touches_inactive_hidden(ms, m_active_h)) {
            ++mi;
            continue;
        }
        const uint16_t ck = synapse_key(cs.src, cs.dst);
        const uint16_t mk = synapse_key(ms.src, ms.dst);
        if (ck == mk) {
            const float w_c_base = std::clamp(
                brain_decode_weight(cs.weight_q), -kBrainLiveWeightMax, kBrainLiveWeightMax
            );
            const float w_m_base = std::clamp(
                brain_decode_weight(ms.weight_q), -kBrainLiveWeightMax, kBrainLiveWeightMax
            );
            const float w_c = c_state.live_weight(ci);
            const float w_m = m_state.live_weight(mi);
            const float delta_c = w_c - w_c_base;
            const float delta_m = w_m - w_m_base;
            const float gap = delta_m - delta_c;
            if (std::abs(gap) > 1e-4f) {
                const int16_t prev_q = c_state.live_weights_q[ci];
                c_state.set_live_weight(ci, w_c + step_alpha * gap);
                if (c_state.live_weights_q[ci] != prev_q) {
                    learned_any = true;
                }
            }
            ++ci;
            ++mi;
        } else if (ck < mk) {
            ++ci;
        } else {
            ++mi;
        }
    }

    if (learned_any) {
        ++total_cultural_imitations_;
    }
}

VisionSocialRelation Simulation::classify_social_relation(uint32_t observer, uint32_t target) const noexcept {
    if (observer >= pool_.count() || target >= pool_.count() ||
        (pool_.flags[target] & kEntityFlagSpore) != 0U) {
        return VisionSocialRelation::None;
    }
    if (pool_.family_id[observer] != 0U && pool_.family_id[observer] == pool_.family_id[target]) {
        return VisionSocialRelation::Kin;
    }
    if (pool_.resolve_dense(pool_.family_parent[observer]) == target ||
        pool_.resolve_dense(pool_.family_parent[target]) == observer) {
        return VisionSocialRelation::Kin;
    }
    if (pool_.group_id[observer] != 0U && pool_.group_id[observer] == pool_.group_id[target]) {
        return (pool_.social_role[target] == SocialRole::Alpha)
            ? VisionSocialRelation::Alpha
            : VisionSocialRelation::Groupmate;
    }
    if (pool_.species_id[observer] == pool_.species_id[target] &&
        pool_.social_role[target] == SocialRole::Alpha) {
        return VisionSocialRelation::Alpha;
    }
    return VisionSocialRelation::PreyOrThreat;
}

MultiVisionReading Simulation::compute_entity_vision(
    uint32_t i,
    Vec3 root_pos,
    Quat root_orient,
    float sensed_kin_density
) const noexcept {
    MultiVisionReading mv{};
    const uint8_t ent_flags = pool_.flags[i];
    const bool is_spore = (ent_flags & kEntityFlagSpore) != 0U;
    const bool is_dormant = (ent_flags & kEntityFlagDormant) != 0U;
    const float eye_base_range = config_.eye_vision_range;
    const uint8_t eye_cnt = EntityPool::mask_eye_count(pool_.organ_mask[i]);
    if (eye_cnt == 0U || is_spore || !(eye_base_range > 0.0f)) {
        return mv;
    }
    const BodyBlueprint& bp_i = pool_.blueprint[i];
    const BodyState& body_i = pool_.body[i];

    const float world_w = config_.world_width;
    const float world_h = config_.world_height;
    const Topology topo = config_.topology;
    const float cos_half_fov = std::cos(config_.eye_half_fov);
    const float ray_step = std::max(2.0f, 0.5f * std::min(fields_.cell_width(), fields_.cell_height()));
    constexpr float kInvSqrt3 = 0.5773502691896258f;
    constexpr float kRidgeClearance = 1.5f;

    const float* xs = pool_.x.data();
    const float* ys = pool_.y.data();
    const float* zs = pool_.z.data();
    const float* radii = pool_.radius.data();
    const float px = root_pos.x;
    const float py = root_pos.y;
    const float pz = root_pos.z;
    const float r_i = radii[i];
    const uint32_t bp_cnt_i = bp_i.count;
    const Quat q_inv = root_orient.conjugate();

    const float eye_wd = fields_.sample_effective_water_depth(px, py);
    const float weather_vis = fields_.sample_vision_weather_scale(px, py, eye_wd);
    const float max_range = eye_base_range * (is_dormant ? 0.25f : 1.0f) * weather_vis;
    float best_primary_dist = max_range + 1.0f;
    float best_threat_dist = max_range + 1.0f;
    float best_mate_dist = max_range + 1.0f;
    float best_obj_dist = max_range + 1.0f;

    auto ray_blocked_3d = [&](Vec3 origin, Vec3 dir, float dist_lim) noexcept -> bool {
        if (dist_lim <= 1e-4f) {
            return false;
        }
        if (world_effects_.ray_blocked_by_ink(origin, dir, dist_lim, config_)) {
            return true;
        }
        for (float d = ray_step; d < dist_lim; d += ray_step) {
            const float rx = origin.x + dir.x * d;
            const float ry = origin.y + dir.y * d;
            const float rz = origin.z + dir.z * d;
            if (topo == Topology::Bounded &&
                (rx < 0.0f || rx >= world_w || ry < 0.0f || ry >= world_h)) {
                return true;
            }
            const float h_ray = fields_.sample_height(rx, ry);
            if (fields_.is_rock_at(rx, ry) && rz <= h_ray + kRockBarrierHeight) {
                return true;
            }
            if (rz < h_ray - kRidgeClearance) {
                return true;
            }
        }
        {
            const float rx = origin.x + dir.x * dist_lim;
            const float ry = origin.y + dir.y * dist_lim;
            const float rz = origin.z + dir.z * dist_lim;
            if (topo == Topology::Bounded &&
                (rx < 0.0f || rx >= world_w || ry < 0.0f || ry >= world_h)) {
                return true;
            }
            const float h_ray = fields_.sample_height(rx, ry);
            if (fields_.is_rock_at(rx, ry) && rz <= h_ray + kRockBarrierHeight) {
                return true;
            }
            if (rz < h_ray - kRidgeClearance) {
                return true;
            }
        }
        return false;
    };

    struct EyeDesc {
        Vec3 off;
        Vec3 dir;
    };
    std::array<EyeDesc, kMaxBodySegments> eyes{};
    uint32_t num_eyes = 0;

    const auto& rock_arr = fields_.rock_mask();
    const auto& detr_arr = fields_.detritus();
    const uint32_t fg_w = fields_.width();

    for (uint32_t k = 0; k < bp_cnt_i; ++k) {
        if (!body_i.is_segment_grown(k) || bp_i.segments[k].type != OrganType::Eye) {
            continue;
        }
        const Vec3 local_dir = body_i.poses[k].local_orient.forward().normalized({1.0f, 0.0f, 0.0f});
        const Vec3 world_dir = root_orient.rotate_vec(local_dir).normalized({1.0f, 0.0f, 0.0f});
        const Vec3 eye_off = root_orient.rotate_vec(body_i.poses[k].local_mid());
        const Vec3 eye_pos = root_pos + eye_off;
        const float eye_rel_ang = wrap_angle(std::atan2(local_dir.y, local_dir.x));
        const float eye_rel_pitch = std::atan2(local_dir.z, std::max(std::hypot(local_dir.x, local_dir.y), 1e-5f));

        float rock_d = max_range + 1.0f;
        float food_d = max_range + 1.0f;
        float food_contrast = 0.0f;
        float food_pitch = eye_rel_pitch;

        const float ink_hit_dist = world_effects_.ray_ink_hit_distance(eye_pos, world_dir, max_range, config_);
        for (float d = ray_step; d <= max_range && d < ink_hit_dist; d += ray_step) {
            const float rx = eye_pos.x + world_dir.x * d;
            const float ry = eye_pos.y + world_dir.y * d;
            const float rz = eye_pos.z + world_dir.z * d;
            if (topo == Topology::Bounded &&
                (rx < 0.0f || rx >= world_w || ry < 0.0f || ry >= world_h)) {
                rock_d = d;
                break;
            }
            int rgx = 0;
            int rgy = 0;
            fields_.world_to_grid(rx, ry, rgx, rgy);
            const size_t ridx = static_cast<size_t>(rgy) * fg_w + static_cast<size_t>(rgx);
            const float terr_h = fields_.sample_height(rx, ry);
            if (rock_arr[ridx] != 0U && rz <= terr_h + kRockBarrierHeight) {
                rock_d = d;
                break;
            }
            if (rz < terr_h - kRidgeClearance) {
                if (fields_.sample_slope(rx, ry) >= 0.55f) {
                    rock_d = d;
                }
                break;
            }
            if (food_d > max_range && detr_arr[ridx] >= 0.25f) {
                float bg_r = 0.0f, bg_g = 0.0f, bg_b = 0.0f;
                fields_.sample_biome_color(rx, ry, bg_r, bg_g, bg_b);
                const float fc = std::clamp(
                    std::sqrt((0.55f - bg_r) * (0.55f - bg_r) +
                              (0.32f - bg_g) * (0.32f - bg_g) +
                              (0.16f - bg_b) * (0.16f - bg_b)) * kInvSqrt3,
                    0.0f, 1.0f
                );
                const float eff_food_range = max_range * (0.35f + 0.65f * fc);
                const Vec3 to_food_w{rx - eye_pos.x, ry - eye_pos.y, terr_h - eye_pos.z};
                const float fd3 = to_food_w.length();
                if (fd3 <= eff_food_range && fd3 <= max_range) {
                    const Vec3 to_food_l = q_inv.rotate_vec(to_food_w);
                    food_d = fd3;
                    food_contrast = fc;
                    food_pitch = std::atan2(to_food_l.z, std::max(std::hypot(to_food_l.x, to_food_l.y), 1e-5f));
                }
            }
        }

        eyes[num_eyes++] = {eye_off, world_dir};

        auto write_obj = [&](VisionReading& slot, float dist_v, float rel_p,
                             float cr, float cg, float cb, float cont, VisionTargetClass cls) noexcept {
            slot.distance = std::clamp(dist_v / max_range, 0.0f, 1.0f);
            slot.rel_angle = eye_rel_ang;
            slot.rel_pitch = rel_p;
            slot.color_r = cr;
            slot.color_g = cg;
            slot.color_b = cb;
            slot.contrast = cont;
            slot.target_class = cls;
            slot.social_rel = VisionSocialRelation::None;
            slot.target_dominance = 0.0f;
            slot.target_dense = EntityHandle::kInvalidSlot;
        };

        if (food_d < rock_d && food_d <= max_range) {
            if (food_d < best_obj_dist) {
                best_obj_dist = food_d;
                write_obj(mv.food_or_hazard, food_d, food_pitch, 0.55f, 0.32f, 0.16f, food_contrast, VisionTargetClass::Food);
            }
            if (food_d < best_primary_dist) {
                best_primary_dist = food_d;
                mv.primary = mv.food_or_hazard;
            }
        } else if (rock_d <= max_range) {
            if (rock_d < best_obj_dist) {
                best_obj_dist = rock_d;
                write_obj(mv.food_or_hazard, rock_d, eye_rel_pitch, 0.30f, 0.28f, 0.26f, 0.5f, VisionTargetClass::Rock);
            }
            if (rock_d < best_primary_dist) {
                best_primary_dist = rock_d;
                mv.primary = mv.food_or_hazard;
            }
        }
    }

    // Interactive WorldObjects (Carcasses, Eggs, FoodCaches) detected in food_or_hazard slot.
    if (config_.enable_world_objects && !world_objects_.empty() && num_eyes > 0U) {
        world_objects_.query_circle(
            px, py, max_range + r_i, config_,
            [&](uint32_t o, float dx, float dy, float /*dist_sq*/) {
                const float obio = std::atomic_ref<const float>(world_objects_.biomass[o]).load(std::memory_order_relaxed);
                if (obio <= 1e-5f) {
                    return;
                }
                const float r_o = world_objects_.radius[o];
                const float dz = world_objects_.z[o] - pz;
                if (std::abs(dz) > max_range + r_i + r_o) {
                    return;
                }
                float bg_r = 0.0f, bg_g = 0.0f, bg_b = 0.0f;
                fields_.sample_biome_color(world_objects_.x[o], world_objects_.y[o], bg_r, bg_g, bg_b);
                const float ocr = world_objects_.color_r[o];
                const float ocg = world_objects_.color_g[o];
                const float ocb = world_objects_.color_b[o];
                const float oc = std::clamp(
                    std::sqrt((ocr - bg_r) * (ocr - bg_r) +
                              (ocg - bg_g) * (ocg - bg_g) +
                              (ocb - bg_b) * (ocb - bg_b)) * kInvSqrt3 + 0.18f,
                    0.0f, 1.0f
                );
                const float eff_obj_range = max_range * (0.40f + 0.60f * oc);
                for (uint32_t e = 0; e < num_eyes; ++e) {
                    const Vec3 to_o{dx - eyes[e].off.x, dy - eyes[e].off.y, dz - eyes[e].off.z};
                    const float cd2 = to_o.length_sq();
                    if (cd2 <= 1e-6f) {
                        continue;
                    }
                    const float cd = std::sqrt(cd2);
                    const float sd = std::max(0.0f, cd - r_o);
                    if (sd > eff_obj_range || (sd >= best_obj_dist && sd >= best_primary_dist)) {
                        continue;
                    }
                    const Vec3 dir_w = to_o * (1.0f / cd);
                    if (dir_w.dot(eyes[e].dir) < cos_half_fov) {
                        continue;
                    }
                    if (ray_blocked_3d(root_pos + eyes[e].off, dir_w, sd)) {
                        continue;
                    }
                    VisionReading cand{};
                    cand.distance = std::clamp(sd / max_range, 0.0f, 1.0f);
                    const Vec3 loc_o = q_inv.rotate_vec(to_o);
                    cand.rel_angle = wrap_angle(std::atan2(loc_o.y, loc_o.x));
                    cand.rel_pitch = std::atan2(loc_o.z, std::max(std::hypot(loc_o.x, loc_o.y), 1e-5f));
                    cand.color_r = ocr;
                    cand.color_g = ocg;
                    cand.color_b = ocb;
                    cand.contrast = oc;
                    cand.target_class = VisionTargetClass::Food;
                    cand.social_rel = VisionSocialRelation::None;
                    cand.target_dominance = 0.0f;
                    cand.target_dense = EntityHandle::kInvalidSlot;
                    if (sd < best_obj_dist) {
                        best_obj_dist = sd;
                        mv.food_or_hazard = cand;
                    }
                    if (sd < best_primary_dist) {
                        best_primary_dist = sd;
                        mv.primary = cand;
                    }
                }
            }
        );
    }

    const uint32_t my_sp = pool_.species_id[i];
    const BiologicalSex my_sex = pool_.sex[i];

    spatial_hash_.query_circle(
        px, py, max_range + r_i, xs, ys, radii, true,
        [&](uint32_t j, float dx, float dy, float /*dist_sq*/) {
            if (j == i || j >= pool_.count()) {
                return;
            }
            const float r_j = radii[j];
            const float dz = zs[j] - pz;
            const float eff_lim_max = max_range + r_i + r_j;
            if (std::abs(dz) > eff_lim_max) {
                return;
            }

            // Hoist cheap 3D distance + Eye FOV cone check BEFORE sampling biome color or social relations:
            // skips >85% of out-of-cone / out-of-range neighbors with zero behavioral difference.
            const float max_need_dist = std::max({best_primary_dist, best_threat_dist, best_mate_dist});
            bool any_eye_in_cone = false;
            for (uint32_t e = 0; e < num_eyes; ++e) {
                const Vec3 to_tgt{dx - eyes[e].off.x, dy - eyes[e].off.y, dz - eyes[e].off.z};
                const float center_d_sq = to_tgt.length_sq();
                if (center_d_sq <= 1e-6f) {
                    continue;
                }
                const float max_surf = std::min(max_range, max_need_dist) + r_j;
                if (center_d_sq > max_surf * max_surf) {
                    continue;
                }
                const float inv_cd = 1.0f / std::sqrt(center_d_sq);
                if ((to_tgt.x * eyes[e].dir.x + to_tgt.y * eyes[e].dir.y + to_tgt.z * eyes[e].dir.z) * inv_cd >= cos_half_fov) {
                    any_eye_in_cone = true;
                    break;
                }
            }
            if (!any_eye_in_cone) {
                return;
            }

            float bg_r = 0.0f;
            float bg_g = 0.0f;
            float bg_b = 0.0f;
            fields_.sample_biome_color(xs[j], ys[j], bg_r, bg_g, bg_b);

            const float tr_c = pool_.color_r[j];
            const float tg_c = pool_.color_g[j];
            const float tb_c = pool_.color_b[j];
            const float dr_c = tr_c - bg_r;
            const float dg_c = tg_c - bg_g;
            const float db_c = tb_c - bg_b;
            float contrast_raw = std::clamp(
                std::sqrt(dr_c * dr_c + dg_c * dg_c + db_c * db_c) * kInvSqrt3,
                0.0f, 1.0f
            );

            // Procedural skin pattern & Crest display contrast modifiers.
            const uint8_t pat_b = pool_.pattern_byte_cached[j];
            const uint8_t pat_type = pat_b & 0x07U;
            const float pat_contrast = static_cast<float>((pat_b >> 5U) & 0x07U) * (1.0f / 7.0f);
            if (pat_type == static_cast<uint8_t>(SkinPatternType::Countershaded)) {
                contrast_raw *= (1.0f - 0.22f * pat_contrast);
            } else if (pat_type == static_cast<uint8_t>(SkinPatternType::CamoSpots)) {
                const BiomeType b_j = fields_.sample_biome(xs[j], ys[j]);
                const bool matching_biome = (b_j == BiomeType::ShallowsReef || b_j == BiomeType::BeachMarsh ||
                                             b_j == BiomeType::Meadow || b_j == BiomeType::Forest);
                contrast_raw *= (1.0f - (matching_biome ? 0.30f : 0.12f) * pat_contrast);
            } else if (pat_type == static_cast<uint8_t>(SkinPatternType::WarningStripes)) {
                contrast_raw += 0.32f * pat_contrast;
            } else if (pat_type == static_cast<uint8_t>(SkinPatternType::BiolumBands)) {
                const float dark_f = 1.0f - fields_.cycle_state().global_sunlight;
                const float glow_j = pool_.glow_cached[j];
                contrast_raw += 0.28f * pat_contrast * (0.35f + 0.45f * glow_j + 0.40f * dark_f);
            }
            if (EntityPool::mask_has_organ(pool_.organ_mask[j], OrganType::Crest)) {
                const float disp_j = pool_.display_cached[j];
                if (disp_j > 0.15f) {
                    contrast_raw += 0.35f * disp_j;
                }
            }
            contrast_raw = std::clamp(contrast_raw, 0.0f, 1.0f);

            // Herd vigilance / dilution bonus: >= 3 nearby groupmates/kin grants +15% contrast detection.
            const float contrast = (config_.enable_social && sensed_kin_density >= 0.50f)
                ? std::min(1.0f, contrast_raw * 1.15f)
                : contrast_raw;
            float eff_range = max_range * (0.25f + 0.75f * contrast);

            // Milestone C: Canopy & rock ledge shelter conceals ground targets (up to 55% vs aerial predators).
            const float tgt_shelter = fields_.sample_shelter(xs[j], ys[j]);
            if (tgt_shelter > 0.01f) {
                const float tgt_terr_z = fields_.sample_height(xs[j], ys[j]);
                const bool tgt_under_cover = (zs[j] <= tgt_terr_z + r_j + 8.0f);
                const bool obs_aerial = (pz > zs[j] + 4.0f) ||
                                        (pool_.sensed_altitude[i] > 0.06f) ||
                                        (body_i.total_wing_area > 2.0f);
                if (tgt_under_cover) {
                    const float atten = obs_aerial ? (0.55f * tgt_shelter) : (0.20f * tgt_shelter);
                    eff_range *= std::max(0.25f, 1.0f - atten);
                }
            }

            const bool target_is_spore = (pool_.flags[j] & kEntityFlagSpore) != 0U;
            const VisionSocialRelation rel = classify_social_relation(i, j);
            const bool compat_mate = !target_is_spore && (pool_.species_id[j] == my_sp) &&
                (my_sex == BiologicalSex::Hermaphrodite ||
                 pool_.sex[j] == BiologicalSex::Hermaphrodite ||
                 my_sex != pool_.sex[j]);
            const bool is_kin_or_mate = !target_is_spore &&
                (rel == VisionSocialRelation::Kin ||
                 rel == VisionSocialRelation::Groupmate ||
                 rel == VisionSocialRelation::Alpha ||
                 compat_mate);

            VisionReading& slot = is_kin_or_mate ? mv.kin_or_mate : mv.threat_or_prey;
            float& best_slot_dist = is_kin_or_mate ? best_mate_dist : best_threat_dist;

            for (uint32_t e = 0; e < num_eyes; ++e) {
                const Vec3 to_tgt{dx - eyes[e].off.x, dy - eyes[e].off.y, dz - eyes[e].off.z};
                const float center_d_sq = to_tgt.length_sq();
                if (center_d_sq <= 1e-6f) {
                    continue;
                }
                const float center_d = std::sqrt(center_d_sq);
                const float surface_d = std::max(0.0f, center_d - radii[j]);
                if (surface_d > eff_range) {
                    continue;
                }
                const bool beats_slot = (surface_d < best_slot_dist) ||
                    (surface_d == best_slot_dist && j < slot.target_dense);
                const bool beats_primary = (surface_d < best_primary_dist) ||
                    (surface_d == best_primary_dist && j < mv.primary.target_dense);
                if (!beats_slot && !beats_primary) {
                    continue;
                }
                const Vec3 dir_w = to_tgt * (1.0f / center_d);
                const float cos_ang = dir_w.dot(eyes[e].dir);
                if (cos_ang < cos_half_fov) {
                    continue;
                }
                if (ray_blocked_3d(root_pos + eyes[e].off, dir_w, surface_d)) {
                    continue;
                }

                VisionReading cand{};
                cand.distance = std::clamp(surface_d / max_range, 0.0f, 1.0f);
                const Vec3 local_to_tgt = q_inv.rotate_vec(to_tgt);
                cand.rel_angle = wrap_angle(std::atan2(local_to_tgt.y, local_to_tgt.x));
                cand.rel_pitch = std::atan2(
                    local_to_tgt.z,
                    std::max(std::hypot(local_to_tgt.x, local_to_tgt.y), 1e-5f)
                );
                cand.color_r = tr_c;
                cand.color_g = tg_c;
                cand.color_b = tb_c;
                cand.contrast = contrast;
                cand.target_class = target_is_spore
                    ? VisionTargetClass::Spore
                    : VisionTargetClass::Creature;
                cand.social_rel = rel;
                cand.target_dominance = pool_.dominance_score[j];
                cand.target_dense = j;

                if (beats_slot) {
                    best_slot_dist = surface_d;
                    slot = cand;
                }
                if (beats_primary) {
                    best_primary_dist = surface_d;
                    mv.primary = cand;
                }
            }
        }
    );
    return mv;
}

Simulation::SocialSenseSample Simulation::compute_entity_social_sensors(uint32_t i) const noexcept {
    SocialSenseSample out{};
    const uint32_t count = pool_.count();
    if (i >= count) {
        return out;
    }
    const bool is_spore = (pool_.flags[i] & kEntityFlagSpore) != 0U;
    const bool social_on = config_.enable_social && !is_spore;
    const float social_r = social_on ? config_.social_radius : 0.0f;
    if (!social_on || social_r <= 0.0f) {
        return out;
    }

    const float* xs = pool_.x.data();
    const float* ys = pool_.y.data();
    const float* zs = pool_.z.data();
    const float* radii = pool_.radius.data();
    const float px = xs[i];
    const float py = ys[i];
    const float pz = zs[i];
    const float ang = pool_.yaw[i];
    const float social_r_sq = social_r * social_r;
    const uint32_t my_gid = pool_.group_id[i];
    const uint32_t my_fid = pool_.family_id[i];
    const uint32_t my_sid = pool_.species_id[i];
    const float my_care = pool_.traits[i].parental_care;

    uint32_t kin_mate_cnt = 0U;
    float herd_sum_dx = 0.0f;
    float herd_sum_dy = 0.0f;
    float herd_wt_sum = 0.0f;
    float align_sum_x = 0.0f;
    float align_sum_y = 0.0f;
    float max_group_alarm = 0.0f;
    float best_rival_dist_sq = std::numeric_limits<float>::infinity();
    uint32_t best_rival_idx = EntityHandle::kInvalidSlot;
    float best_rival_dom = 0.0f;
    float best_child_dist_sq = std::numeric_limits<float>::infinity();
    float best_child_dx = 0.0f;
    float best_child_dy = 0.0f;
    uint32_t best_child_idx = EntityHandle::kInvalidSlot;

    spatial_hash_.query_circle(
        px, py, social_r, xs, ys, radii, true,
        [&](uint32_t j, float dx, float dy, float dist_sq) {
            if (j == i || j >= count) {
                return;
            }
            const float dz = zs[j] - pz;
            const float dist3_sq = dist_sq + dz * dz;
            if (dist3_sq > social_r_sq ||
                (pool_.flags[j] & (kEntityFlagSpore | kEntityFlagDormant)) != 0U) {
                return;
            }
            const bool same_grp = (my_gid != 0U && pool_.group_id[j] == my_gid);
            const bool same_fam = (my_fid != 0U && pool_.family_id[j] == my_fid);
            const bool same_sp = (pool_.species_id[j] == my_sid);
            if (same_grp || same_fam) {
                ++kin_mate_cnt;
                const float d_xy = std::sqrt(dist_sq);
                const float atten = 1.0f - 0.5f * std::min(1.0f, d_xy / std::max(social_r, 1.0f));
                const float al = pool_.alarm_level[j] * atten;
                if (al > max_group_alarm) {
                    max_group_alarm = al;
                }
            }
            if (same_grp) {
                const float wt = (pool_.social_role[j] == SocialRole::Alpha) ? 2.0f : 1.0f;
                herd_sum_dx += dx * wt;
                herd_sum_dy += dy * wt;
                herd_wt_sum += wt;
                align_sum_x += std::cos(pool_.yaw[j]) * wt;
                align_sum_y += std::sin(pool_.yaw[j]) * wt;
            }
            if (same_fam && my_care >= 0.30f &&
                pool_.social_role[j] == SocialRole::Juvenile &&
                pool_.resolve_dense(pool_.family_parent[j]) == i) {
                const bool child_needs =
                    (pool_.alarm_level[j] > 0.25f) ||
                    (pool_.energy[j] < 0.72f * pool_.max_energy[j]);
                if (child_needs &&
                    (dist3_sq < best_child_dist_sq ||
                     (dist3_sq == best_child_dist_sq && j < best_child_idx))) {
                    best_child_dist_sq = dist3_sq;
                    best_child_dx = dx;
                    best_child_dy = dy;
                    best_child_idx = j;
                }
            }
            if ((same_grp || same_sp) && pool_.social_role[j] != SocialRole::Juvenile &&
                (pool_.social_role[j] == SocialRole::Alpha || pool_.traits[j].dominance_drive >= 0.30f)) {
                if (dist3_sq < best_rival_dist_sq ||
                    (dist3_sq == best_rival_dist_sq && j < best_rival_idx)) {
                    best_rival_dist_sq = dist3_sq;
                    best_rival_idx = j;
                    best_rival_dom = pool_.dominance_score[j];
                }
            }
        }
    );

    bool has_anchor = false;
    float anc_dx = 0.0f;
    float anc_dy = 0.0f;
    if (pool_.social_role[i] == SocialRole::Juvenile) {
        const uint32_t p = pool_.resolve_dense(pool_.family_parent[i]);
        if (p != EntityHandle::kInvalidSlot && p != i && p < count) {
            const Vec2 dp = shortest_delta_vec(
                {px, py}, {xs[p], ys[p]},
                config_.world_width, config_.world_height, config_.topology
            );
            anc_dx = dp.x;
            anc_dy = dp.y;
            has_anchor = true;
        }
    }
    if (!has_anchor && best_child_idx != EntityHandle::kInvalidSlot) {
        anc_dx = best_child_dx;
        anc_dy = best_child_dy;
        has_anchor = true;
    }
    if (!has_anchor && herd_wt_sum > 0.0f) {
        anc_dx = herd_sum_dx / herd_wt_sum;
        anc_dy = herd_sum_dy / herd_wt_sum;
        has_anchor = true;
    }
    if (!has_anchor && my_gid != 0U) {
        const uint32_t a = pool_.resolve_dense(pool_.group_alpha[i]);
        if (a != EntityHandle::kInvalidSlot && a != i && a < count) {
            const Vec2 da = shortest_delta_vec(
                {px, py}, {xs[a], ys[a]},
                config_.world_width, config_.world_height, config_.topology
            );
            anc_dx = da.x;
            anc_dy = da.y;
            has_anchor = true;
        }
    }

    if (has_anchor) {
        const float ad = std::hypot(anc_dx, anc_dy);
        out.social_ang = (ad > 1e-4f)
            ? (wrap_angle(std::atan2(anc_dy, anc_dx) - ang) / kPi)
            : 0.0f;
        out.social_dist = std::clamp(ad / social_r, 0.0f, 1.0f);
    }
    out.kin_density = std::min(1.0f, static_cast<float>(kin_mate_cnt) / 6.0f);
    const float alen = std::hypot(align_sum_x, align_sum_y);
    out.herd_align_dir = (alen > 1e-4f)
        ? Vec2{align_sum_x / alen, align_sum_y / alen}
        : Vec2{0.0f, 0.0f};
    out.group_alarm = std::clamp(max_group_alarm, 0.0f, 1.0f);
    out.dom_diff = (best_rival_idx != EntityHandle::kInvalidSlot)
        ? std::tanh((best_rival_dom - pool_.dominance_score[i]) * 0.25f)
        : 0.0f;

    uint32_t tgt_idx = pool_.resolve_dense(pool_.pack_target[i]);
    if ((tgt_idx == EntityHandle::kInvalidSlot || tgt_idx == i || tgt_idx >= count) && my_gid != 0U) {
        const uint32_t a = pool_.resolve_dense(pool_.group_alpha[i]);
        if (a != EntityHandle::kInvalidSlot && a < count) {
            tgt_idx = pool_.resolve_dense(pool_.pack_target[a]);
        }
    }
    if (tgt_idx != EntityHandle::kInvalidSlot && tgt_idx != i && tgt_idx < count) {
        const Vec2 dtgt = shortest_delta_vec(
            {px, py}, {xs[tgt_idx], ys[tgt_idx]},
            config_.world_width, config_.world_height, config_.topology
        );
        const float td = std::hypot(dtgt.x, dtgt.y);
        if (td > 1e-4f && td <= 2.5f * social_r) {
            out.pack_target_ang = wrap_angle(std::atan2(dtgt.y, dtgt.x) - ang) / kPi;
        }
    }
    return out;
}

bool Simulation::evaluate_entity_brain_debug(uint32_t dense_idx, BrainDebugState& out) const noexcept {
    if (dense_idx >= pool_.count()) {
        return false;
    }
    const float px = pool_.x[dense_idx];
    const float py = pool_.y[dense_idx];
    const float pz = pool_.z[dense_idx];
    const float ang = pool_.yaw[dense_idx];
    const float cos_a = std::cos(ang);
    const float sin_a = std::sin(ang);
    const float lx_u = -sin_a;
    const float ly_u = cos_a;
    const float look_ahead = std::max(fields_.cell_width(), fields_.cell_height()) * 1.25f;
    const Vec3 root_pos{px, py, pz};
    const Quat q_root = Quat::from_euler_yxz(ang, pool_.pitch[dense_idx], pool_.roll[dense_idx]);

    // Sample live environmental fields, social neighborhood, 3-slot vision, and acoustics without mutating pool_
    // so live inspection works identically before step(), after step(), and right after .ccworld reload.
    const SocialSenseSample soc = compute_entity_social_sensors(dense_idx);
    const MultiVisionReading mv = compute_entity_vision(dense_idx, root_pos, q_root, soc.kin_density);
    const float wdepth_d = fields_.sample_effective_water_depth(px, py);
    Vec2 flow = fields_.sample_flow(px, py);
    if (config_.enable_weather && wdepth_d <= 0.0f && fields_.sample_river_flux(px, py) < 0.05f) {
        flow += fields_.sample_wind(px, py, pz) * 0.35f;
    }
    const std::array<Vec2, 3> pgrad = {{
        fields_.sample_pheromone_gradient(0, px, py),
        fields_.sample_pheromone_gradient(1, px, py),
        fields_.sample_pheromone_gradient(2, px, py),
    }};
    const PhysiologyTraits& tr = pool_.traits[dense_idx];
    const float depth_scale = std::max(config_.terrain_height_scale, 1.0f);
    const float core_rz = std::max(0.5f, pool_.blueprint[dense_idx].segments[0].radius_y);
    const float sea_z_d = fields_.effective_sea_level_z();
    const float terr_z_d = sea_z_d - wdepth_d;
    const bool is_underwater = (pz < sea_z_d);
    const bool is_spore = (pool_.flags[dense_idx] & kEntityFlagSpore) != 0U;

    AcousticSenseResult snd{};
    if (!is_spore) {
        const bool has_ear = EntityPool::mask_has_organ(pool_.organ_mask[dense_idx], OrganType::Ear);
        snd = acoustics_.sense(
            px, py, pz, ang, is_underwater,
            pool_.id[dense_idx], pool_.species_id[dense_idx], pool_.group_id[dense_idx], pool_.family_id[dense_idx],
            has_ear ? 2.5f : 1.0f, config_
        );
        if (!has_ear && snd.intensity > 0.0f) {
            snd.rel_ang = std::round(snd.rel_ang * 4.0f) * 0.25f;
        }
    }

    std::array<float, kBrainSensorCount> sensors{};
    sensors[S_ENERGY] = pool_.energy[dense_idx] / std::max(pool_.max_energy[dense_idx], 1e-4f);
    sensors[S_HP] = pool_.hp[dense_idx] / std::max(pool_.max_hp[dense_idx], 1e-4f);
    sensors[S_OXYGEN] = pool_.oxygen[dense_idx];
    sensors[S_HYDRATION] = pool_.hydration[dense_idx];
    sensors[S_TOXIN] = std::min(2.0f, pool_.toxin_load[dense_idx] * 0.05f);
    sensors[S_SUN] = fields_.sample_sunlight(px, py);
    sensors[S_TEMP_DIFF] = std::clamp((fields_.sample_temperature(px, py) - tr.temp_preference) * 0.05f, -1.0f, 1.0f);
    const float inv_area = 1.0f / fields_.cell_area_scale();
    sensors[S_NUTRIENT] = fields_.sample_nutrient(px, py) * inv_area;
    sensors[S_PLANT] = fields_.sample_plant(px, py) * inv_area;
    sensors[S_DETRITUS] = fields_.sample_detritus(px, py) * inv_area;

    sensors[S_WATER_DEPTH] = std::clamp(wdepth_d / depth_scale, -2.0f, 2.0f);
    sensors[S_SLOPE_FWD] = compute_forward_slope(px, py, pz, core_rz, cos_a, sin_a, look_ahead, pool_.touched_rock[dense_idx]);
    sensors[S_PITCH] = pool_.pitch[dense_idx];
    sensors[S_LIMB_CONTACT] = pool_.limb_contact_frac[dense_idx];

    sensors[S_FLOW_FWD] = (flow.x * cos_a + flow.y * sin_a) * 0.05f;
    sensors[S_FLOW_LAT] = (flow.x * lx_u + flow.y * ly_u) * 0.05f;
    sensors[S_PHERO0] = fields_.sample_pheromone(0, px, py);
    sensors[S_PHERO1] = fields_.sample_pheromone(1, px, py);
    sensors[S_PHERO2] = fields_.sample_pheromone(2, px, py);
    sensors[S_P0_LAT] = pgrad[0].x * lx_u + pgrad[0].y * ly_u;
    sensors[S_P1_LAT] = pgrad[1].x * lx_u + pgrad[1].y * ly_u;

    sensors[S_TOUCH_ENT] = (pool_.touched_entity[dense_idx] != 0U) ? 1.0f : 0.0f;
    sensors[S_LATCH] = (pool_.latch_type[dense_idx] != LatchType::None) ? 1.0f : 0.0f;

    const float clk = static_cast<float>(pool_.age_ticks[dense_idx]) * 0.05f;
    sensors[S_CLOCK_SIN] = std::sin(clk);
    sensors[S_CLOCK_COS] = std::cos(clk);

    sensors[S_SOCIAL_ANG] = soc.social_ang;
    sensors[S_SOCIAL_DIST] = soc.social_dist;
    sensors[S_KIN_DENSITY] = soc.kin_density;
    sensors[S_DOM_DIFF] = soc.dom_diff;
    sensors[S_PACK_TGT_ANG] = soc.pack_target_ang;
    sensors[S_ALARM] = std::max(pool_.alarm_level[dense_idx], soc.group_alarm);
    sensors[S_SOCIAL_ROLE] = static_cast<float>(pool_.social_role[dense_idx]) * 0.25f;
    sensors[S_ALTITUDE] = std::clamp(std::max(0.0f, pz - std::max(terr_z_d, sea_z_d)) / depth_scale, 0.0f, 1.0f);
    sensors[S_UPDRAFT] = fields_.sample_updraft(px, py);
    if (config_.enable_micro_fauna && !is_spore && micro_pool_.count() > 0U) {
        const float m_search = std::max(config_.sensor_radius, 64.0f);
        const MicroQueryResult mq = micro_pool_.find_nearest_edible(px, py, pz, ang, m_search, config_);
        if (mq.index != kInvalidMicroIdx) {
            const float norm_d = std::clamp(mq.distance / m_search, 0.0f, 1.0f);
            sensors[S_MICRO_DIST] = (norm_d < 0.999f)
                ? std::clamp(1.0f - norm_d, 0.0f, 1.0f)
                : 0.0f;
            sensors[S_MICRO_ANG] = mq.rel_yaw / kPi;
        }
    }

    const float self_dom = pool_.dominance_score[dense_idx];
    const VisionReading& vt = mv.threat_or_prey;
    if (vt.target_class != VisionTargetClass::None) {
        sensors[S_THREAT_DIST] = std::clamp(1.0f - vt.distance, 0.05f, 1.0f);
        sensors[S_THREAT_ANG] = vt.rel_angle / kPi;
        sensors[S_THREAT_PITCH] = vt.rel_pitch / (0.5f * kPi);
        sensors[S_THREAT_R] = vt.color_r;
        sensors[S_THREAT_G] = vt.color_g;
        sensors[S_THREAT_B] = vt.color_b;
        sensors[S_THREAT_CONTRAST] = vt.contrast;
        sensors[S_THREAT_DOM] = std::tanh((vt.target_dominance - self_dom) * 0.25f);
    }

    const VisionReading& vm = mv.kin_or_mate;
    if (vm.target_class != VisionTargetClass::None) {
        sensors[S_MATE_DIST] = std::clamp(1.0f - vm.distance, 0.05f, 1.0f);
        sensors[S_MATE_ANG] = vm.rel_angle / kPi;
        sensors[S_MATE_DOM] = std::tanh((vm.target_dominance - self_dom) * 0.25f);
        float rel_v = 0.33f;
        if (vm.social_rel == VisionSocialRelation::Groupmate) rel_v = 0.67f;
        else if (vm.social_rel == VisionSocialRelation::Alpha) rel_v = 1.0f;
        sensors[S_MATE_REL] = rel_v;
    }

    const VisionReading& vo = mv.food_or_hazard;
    if (vo.target_class != VisionTargetClass::None) {
        sensors[S_OBJ_DIST] = std::clamp(1.0f - vo.distance, 0.05f, 1.0f);
        sensors[S_OBJ_ANG] = vo.rel_angle / kPi;
        sensors[S_OBJ_PITCH] = vo.rel_pitch / (0.5f * kPi);
        sensors[S_OBJ_CLASS] = (vo.target_class == VisionTargetClass::Food) ? 1.0f : -1.0f;
    }

    sensors[S_SOUND_INTENSITY] = snd.intensity;
    sensors[S_SOUND_ANG] = snd.rel_ang;
    sensors[S_SOUND_PITCH] = snd.pitch;
    sensors[S_SOUND_IS_KIN] = snd.is_kin;
    const float spd = std::sqrt(
        pool_.vx[dense_idx] * pool_.vx[dense_idx] +
        pool_.vy[dense_idx] * pool_.vy[dense_idx] +
        pool_.vz[dense_idx] * pool_.vz[dense_idx]
    );
    sensors[S_SPEED] = std::tanh(spd / 25.0f);
    sensors[S_SHELTER] = fields_.sample_shelter(px, py);
    const float mat_ticks = static_cast<float>(std::max<uint32_t>(config_.juvenile_bond_max_age_ticks, 1U));
    sensors[S_AGE_NORM] = std::clamp(static_cast<float>(pool_.age_ticks[dense_idx]) / mat_ticks, 0.0f, 1.0f);

    const BrainDriveContext dctx = build_drive_context(dense_idx, sensors);
    BrainRuntimeState state_copy = pool_.brain_state[dense_idx];
    std::array<float, kBrainOutputCount> outputs{};
    step_brain(pool_.brain[dense_idx], sensors, dctx, config_.dt, state_copy, outputs, &out, false);
    return true;
}

void Simulation::step() {
    const bool strict_det = (config_.determinism_mode == DeterminismMode::StrictBitwise);
    spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count(), &thread_pool_, strict_det);
    if (config_.enable_micro_fauna) {
        micro_pool_.rebuild_spatial_grid(config_, &thread_pool_, strict_det);
    }
    if (acoustics_.is_grid_dirty()) {
        acoustics_.rebuild_spatial_grid(config_);
    }
    if (config_.enable_world_objects && !world_objects_.empty()) {
        world_objects_.rebuild_spatial_grid(config_);
    }
    phase1_parallel_compute();
    if (strict_det) {
        phase2_ordered_commit();
    } else {
        phase2_fast_parallel_commit();
    }
    run_abiogenesis_floor();
    ++tick_;
    const float prev_sea_z = fields_.effective_sea_level_z();
    const uint32_t field_stride = std::max(1U, config_.field_step_interval_ticks);
    if (field_stride == 1U || (tick_ % field_stride) == 0ULL) {
        fields_.step(tick_, config_.dt * static_cast<float>(field_stride), &thread_pool_);
    } else {
        fields_.update_cycle_only(tick_);
    }
    // Deterministic storm thunder & sky-to-terrain visual lightning bolts (zero matter change).
    if (config_.enable_weather && config_.weather_intensity > 0.05f) {
        const WeatherState& ws = fields_.weather_state();
        for (size_t fi = 0; fi < ws.fronts.size(); ++fi) {
            const WeatherFront& wf = ws.fronts[fi];
            if (wf.active == 0U || wf.kind != WeatherKind::Thunderstorm) {
                continue;
            }
            const float eff_str = wf.peak_intensity * config_.weather_intensity;
            if (eff_str < 0.55f) {
                continue;
            }
            Rng l_rng(derive_seed(config_.seed, tick_, 0x424F4C54ULL ^ (static_cast<uint64_t>(fi) << 32U)));
            const float bolt_prob = std::clamp(0.012f * eff_str, 0.002f, 0.045f);
            if (l_rng.next_f32() < bolt_prob) {
                const float r_frac = std::sqrt(l_rng.uniform_f32(0.0f, 0.55f));
                const float theta = l_rng.uniform_f32(0.0f, kTwoPi);
                const float lx = std::cos(theta) * r_frac * std::min(wf.rx, 0.45f * config_.world_width);
                const float ly = std::sin(theta) * r_frac * std::min(wf.ry, 0.45f * config_.world_height);
                const float ca = std::cos(wf.angle);
                const float sa = std::sin(wf.angle);
                const float sx = apply_topology_coord(wf.cx + lx * ca - ly * sa, config_.world_width, config_.topology);
                const float sy = apply_topology_coord(wf.cy + lx * sa + ly * ca, config_.world_height, config_.topology);
                const float gnd_z = std::max(fields_.sample_height(sx, sy), fields_.effective_sea_level_z());
                const float sky_z = gnd_z + std::max(75.0f, 0.65f * config_.terrain_height_scale);

                fields_.trigger_lightning_flash(0.95f);

                AcousticEvent thunder{};
                thunder.x = sx;
                thunder.y = sy;
                thunder.z = gnd_z + 10.0f;
                thunder.intensity = 1.15f;
                thunder.radius = 900.0f;
                thunder.pitch = 0.08f;
                thunder.kind = SoundKind::Alarm;
                thunder.is_underwater = 0U;
                (void)acoustics_.emit(thunder);

                if (world_effects_.count() + kWorldEffectVisualReserve < world_effects_.capacity()) {
                    WorldEffectDesc bolt{};
                    bolt.kind = WorldEffectKind::ElectricPulse;
                    bolt.x = sx;
                    bolt.y = sy;
                    bolt.z = sky_z;
                    bolt.vx = sx;
                    bolt.vy = sy;
                    bolt.vz = gnd_z;
                    bolt.radius = 4.5f;
                    bolt.max_radius = 12.0f;
                    bolt.color_r = 0.88f;
                    bolt.color_g = 0.94f;
                    bolt.color_b = 1.00f;
                    bolt.payload = 0.0f;
                    bolt.max_age_ticks = 14U;
                    bolt.flags = kWorldEffectFlagHasEndpoint;
                    (void)world_effects_.spawn(bolt);
                }
                break;
            }
        }
    }
    const float new_sea_z = fields_.effective_sea_level_z();
    if (new_sea_z != prev_sea_z) {
        const uint32_t post_cnt = pool_.count();
        for (uint32_t i = 0; i < post_cnt; ++i) {
            const float core_r = std::max(0.5f, segment_bounding_radius(pool_.blueprint[i].segments[0]));
            if (compute_water_blend(pool_.z[i], new_sea_z, core_r) !=
                compute_water_blend(pool_.z[i], prev_sea_z, core_r)) {
                sync_entity_poses(i);
            }
        }
    }
    spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count(), &thread_pool_, strict_det);
    if (config_.enable_social && config_.social_update_interval_ticks > 0U &&
        (tick_ % config_.social_update_interval_ticks) == 0ULL) {
        update_social_groups();
    }
}

void Simulation::step_n(uint64_t steps) {
    for (uint64_t s = 0; s < steps; ++s) {
        step();
    }
}

void Simulation::phase1_parallel_compute() {
    const uint32_t count = pool_.count();
    if (config_.enable_micro_fauna) {
        crest_lure_count_ = 0U;
        if (count > 0U && micro_pool_.count() > 0U) {
            const float sea_z_l = fields_.effective_sea_level_z();
            const float sun_l = fields_.cycle_state().global_sunlight;
            for (uint32_t i = 0; i < count && crest_lure_count_ < crest_lures_.size(); ++i) {
                if ((pool_.flags[i] & (kEntityFlagDormant | kEntityFlagSpore)) != 0U) {
                    continue;
                }
                if (!EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Crest)) {
                    continue;
                }
                const float disp = clamp_finite(pool_.actuators[i].display, 0.0f, 1.0f);
                const float glow = clamp_finite(pool_.actuators[i].color_glow, 0.0f, 1.0f);
                const bool biolum_pat = ((pool_.pattern_byte_cached[i] & 0x07U) ==
                                         static_cast<uint8_t>(SkinPatternType::BiolumBands));
                const float lure_glow = std::max(glow, biolum_pat ? 0.55f : 0.0f);
                if (disp <= 0.30f || lure_glow <= 0.20f) {
                    continue;
                }
                const bool uw = (pool_.z[i] < sea_z_l);
                const float depth_below_sea = sea_z_l - pool_.z[i];
                const bool dark_enough = (sun_l < 0.55f) || (uw && depth_below_sea > 6.0f);
                if (!dark_enough) {
                    continue;
                }
                MicroLure& lu = crest_lures_[crest_lure_count_++];
                lu.x = pool_.x[i];
                lu.y = pool_.y[i];
                lu.z = pool_.z[i];
                lu.radius = 48.0f + 56.0f * disp * lure_glow;
                lu.strength = std::clamp(disp * lure_glow * 1.4f, 0.2f, 1.5f);
                lu.underwater = uw ? 1U : 0U;
            }
        }
        micro_pool_.phase1_parallel_compute(
            fields_, config_, tick_, &thread_pool_,
            crest_lure_count_ > 0U ? crest_lures_.data() : nullptr,
            crest_lure_count_
        );
    }
    if (count == 0U) {
        return;
    }

    // Snapshot immutable tick-start display & glow caches so Pass 1A vision queries
    // never race with concurrent CTRNN writes to pool_.actuators[j].
    for (uint32_t i = 0; i < count; ++i) {
        pool_.display_cached[i] = clamp_finite(pool_.actuators[i].display, 0.0f, 1.0f);
        pool_.glow_cached[i] = clamp_finite(pool_.actuators[i].color_glow, 0.0f, 1.0f);
    }

    const float dt = config_.dt;
    const float sensor_r = config_.sensor_radius;
    const float flow_drag = config_.flow_drag;
    const float look_ahead = std::max(fields_.cell_width(), fields_.cell_height()) * 1.25f;
    const float sea_z = fields_.effective_sea_level_z();
    const float depth_scale = std::max(config_.terrain_height_scale, 1.0f);

    const float* xs = pool_.x.data();
    const float* ys = pool_.y.data();
    const float* zs = pool_.z.data();
    const float* radii = pool_.radius.data();
    const bool strict_det = (config_.determinism_mode == DeterminismMode::StrictBitwise);
    const bool sim_lod_on = config_.enable_sim_lod && !strict_det;
    const uint32_t eff_p_stride = strict_det ? 1U : std::max(1U, config_.perception_stride_ticks);
    const uint32_t eff_brain_stride = strict_det ? 1U : std::max(1U, config_.brain_cruise_stride_ticks);
    const uint32_t eff_fk_stride = strict_det ? 1U : std::max(1U, config_.fk_cruise_stride_ticks);

    // ========================================================================
    // Pass 1A (Parallel, read-only across other entities j):
    //   1. 60 Hz 3D environmental field sensing
    //   2. 60 Hz tight query_narrow_contacts broadphase + lazy 3D capsule narrowphase
    //   3. 3-tier Adaptive Sim-LOD classification + staggered 15 Hz long-range perception
    //   4. Sparse Plastic CTRNN + Homeostatic Drives execution -> actuators
    // ========================================================================
    thread_pool_.parallel_for(0, count, 64, [&](size_t begin, size_t end) {
        for (size_t idx_s = begin; idx_s < end; ++idx_s) {
            const uint32_t i = static_cast<uint32_t>(idx_s);
            const float px = xs[i];
            const float py = ys[i];
            const float pz = zs[i];
            const float ang = pool_.yaw[i];
            const float cos_a = std::cos(ang);
            const float sin_a = std::sin(ang);
            const float r_i = radii[i];
            const uint8_t ent_flags = pool_.flags[i];
            const bool is_spore = (ent_flags & kEntityFlagSpore) != 0U;
            const bool is_dormant_flag = (ent_flags & kEntityFlagDormant) != 0U;
            const bool manual_ctrl = (ent_flags & kEntityFlagManualControl) != 0U;
            const uint64_t eid_i = pool_.id[i];
            const bool is_inspected = (inspected_entity_id_ != 0ULL && eid_i == inspected_entity_id_);

            const Vec3 root_pos{px, py, pz};
            const Quat q_i = Quat::from_euler_yxz(ang, pool_.pitch[i], pool_.roll[i]);

            // 1. Sample 3D environmental fields (read-only), normalized to areal density per 16x16 patch.
            const float inv_area = 1.0f / fields_.cell_area_scale();
            const float sun = fields_.sample_sunlight(px, py);
            const float temp = fields_.sample_temperature(px, py);
            const float nutr = fields_.sample_nutrient(px, py) * inv_area;
            const float plant = fields_.sample_plant(px, py) * inv_area;
            const float detr = fields_.sample_detritus(px, py) * inv_area;
            const float wdepth = fields_.sample_effective_water_depth(px, py);
            const Vec2 flow = fields_.sample_flow(px, py);
            const Vec2 wind_here = (config_.enable_weather && wdepth <= 0.0f)
                ? fields_.sample_wind(px, py, pz)
                : Vec2{0.0f, 0.0f};
            const Vec2 sensed_flow = (config_.enable_weather && wdepth <= 0.0f && fields_.sample_river_flux(px, py) < 0.05f)
                ? (flow + wind_here * 0.35f)
                : flow;
            const float p0 = fields_.sample_pheromone(0, px, py);
            const float p1 = fields_.sample_pheromone(1, px, py);
            const float p2 = fields_.sample_pheromone(2, px, py);
            const Vec2 grad_p0 = fields_.sample_pheromone_gradient(0, px, py);
            const Vec2 grad_p1 = fields_.sample_pheromone_gradient(1, px, py);
            const Vec2 grad_p2 = fields_.sample_pheromone_gradient(2, px, py);

            pool_.sensed_sunlight[i] = sun;
            pool_.sensed_temperature[i] = temp;
            pool_.sensed_nutrient[i] = nutr;
            pool_.sensed_plant[i] = plant;
            pool_.sensed_detritus[i] = detr;
            pool_.sensed_water_depth[i] = std::clamp(wdepth / depth_scale, -2.0f, 2.0f);
            const float core_rz_i = pool_.core_rz_cached[i];
            pool_.sensed_slope_fwd[i] = compute_forward_slope(px, py, pz, core_rz_i, cos_a, sin_a, look_ahead, pool_.touched_rock[i]);
            pool_.sensed_flow_x[i] = sensed_flow.x;
            pool_.sensed_flow_y[i] = sensed_flow.y;
            pool_.sensed_pheromone_0[i] = p0;
            pool_.sensed_pheromone_1[i] = p1;
            pool_.sensed_pheromone_2[i] = p2;
            pool_.sensed_pheromone_grad[i] = {grad_p0, grad_p1, grad_p2};

            const float terr_z_i = sea_z - wdepth;
            const float alt_i = std::max(0.0f, pz - std::max(terr_z_i, sea_z));
            pool_.sensed_altitude[i] = std::clamp(alt_i / depth_scale, 0.0f, 1.0f);
            pool_.sensed_updraft[i] = fields_.sample_updraft(px, py);
            pool_.sensed_shelter[i] = fields_.sample_shelter(px, py);

            // 2. Tight 60 Hz collision broadphase (query_narrow_contacts, j > i) with lazy capsule evaluation:
            //    entity i's 24 segments are transformed ONLY if at least one neighbor j > i overlaps its 3D bounding sphere!
            CellContact* my_contacts = contacts_.data() + static_cast<size_t>(i) * kMaxContactsPerEntity;
            uint32_t my_contact_cnt = 0U;
            bool caps_i_ready = false;
            uint32_t bp_cnt_i = 0U;
            std::array<Vec3, kMaxBodySegments> cap_a0{};
            std::array<Vec3, kMaxBodySegments> cap_a1{};
            std::array<float, kMaxBodySegments> seg_r_i{};
            std::array<float, kMaxBodySegments> seg_zmin_i{};
            std::array<float, kMaxBodySegments> seg_zmax_i{};

            spatial_hash_.query_narrow_contacts(
                i, px, py, r_i, xs, ys, radii,
                [&](uint32_t j, float dx, float dy, float dist_sq) {
                    const float dz = zs[j] - pz;
                    const float bound_sum = r_i + radii[j];
                    if (std::abs(dz) >= bound_sum || (dist_sq + dz * dz) >= bound_sum * bound_sum) {
                        return;
                    }

                    const BodyBlueprint& bp_i = pool_.blueprint[i];
                    const BodyState& body_i = pool_.body[i];
                    if (!caps_i_ready) {
                        caps_i_ready = true;
                        bp_cnt_i = bp_i.count;
                        for (uint32_t a = 0; a < bp_cnt_i; ++a) {
                            if (!body_i.is_segment_grown(a)) {
                                continue;
                            }
                            const float ra = (bp_cnt_i == 1U)
                                ? body_i.bounding_radius
                                : segment_bounding_radius(bp_i.segments[a]);
                            seg_r_i[a] = ra;
                            if (bp_cnt_i == 1U) {
                                const Vec3 m = q_i.rotate_vec(body_i.poses[a].local_mid());
                                cap_a0[a] = m;
                                cap_a1[a] = m;
                                seg_zmin_i[a] = pz + m.z - ra;
                                seg_zmax_i[a] = pz + m.z + ra;
                            } else {
                                const Vec3 j0 = q_i.rotate_vec(body_i.poses[a].local_joint);
                                const Vec3 t0 = q_i.rotate_vec(body_i.poses[a].local_tip);
                                const Vec3 mid = (j0 + t0) * 0.5f;
                                const Vec3 seg_vec = t0 - j0;
                                const float seg_len = seg_vec.length();
                                const float half_in = std::max(0.0f, 0.5f * seg_len - ra);
                                const Vec3 half_vec = (seg_len > 1e-5f && half_in > 0.0f)
                                    ? (seg_vec * (half_in / seg_len))
                                    : Vec3{};
                                cap_a0[a] = mid - half_vec;
                                cap_a1[a] = mid + half_vec;
                                seg_zmin_i[a] = pz + std::min(cap_a0[a].z, cap_a1[a].z) - ra;
                                seg_zmax_i[a] = pz + std::max(cap_a0[a].z, cap_a1[a].z) + ra;
                            }
                        }
                    }

                    const BodyBlueprint& bp_j = pool_.blueprint[j];
                    const BodyState& body_j = pool_.body[j];
                    const Quat q_j = Quat::from_euler_yxz(pool_.yaw[j], pool_.pitch[j], pool_.roll[j]);
                    const Vec3 rel_root_j{dx, dy, dz};

                    std::array<Vec3, kMaxBodySegments> cap_b0{};
                    std::array<Vec3, kMaxBodySegments> cap_b1{};
                    std::array<float, kMaxBodySegments> seg_r_j{};
                    std::array<float, kMaxBodySegments> seg_zmin_j{};
                    std::array<float, kMaxBodySegments> seg_zmax_j{};
                    const uint32_t bp_cnt_j = bp_j.count;
                    for (uint32_t b = 0; b < bp_cnt_j; ++b) {
                        if (!body_j.is_segment_grown(b)) {
                            continue;
                        }
                        const float rb = (bp_cnt_j == 1U)
                            ? body_j.bounding_radius
                            : segment_bounding_radius(bp_j.segments[b]);
                        seg_r_j[b] = rb;
                        if (bp_cnt_j == 1U) {
                            const Vec3 m = q_j.rotate_vec(body_j.poses[b].local_mid());
                            cap_b0[b] = m;
                            cap_b1[b] = m;
                            seg_zmin_j[b] = zs[j] + m.z - rb;
                            seg_zmax_j[b] = zs[j] + m.z + rb;
                        } else {
                            const Vec3 j0 = q_j.rotate_vec(body_j.poses[b].local_joint);
                            const Vec3 t0 = q_j.rotate_vec(body_j.poses[b].local_tip);
                            const Vec3 mid = (j0 + t0) * 0.5f;
                            const Vec3 seg_vec = t0 - j0;
                            const float seg_len = seg_vec.length();
                            const float half_in = std::max(0.0f, 0.5f * seg_len - rb);
                            const Vec3 half_vec = (seg_len > 1e-5f && half_in > 0.0f)
                                ? (seg_vec * (half_in / seg_len))
                                : Vec3{};
                            cap_b0[b] = mid - half_vec;
                            cap_b1[b] = mid + half_vec;
                            seg_zmin_j[b] = zs[j] + std::min(cap_b0[b].z, cap_b1[b].z) - rb;
                            seg_zmax_j[b] = zs[j] + std::max(cap_b0[b].z, cap_b1[b].z) + rb;
                        }
                    }

                    std::array<CellContact, kMaxContactsPerPair> pair_contacts{};
                    uint32_t pair_cnt = 0U;

                    for (uint32_t a = 0; a < bp_cnt_i; ++a) {
                        if (!body_i.is_segment_grown(a)) {
                            continue;
                        }
                        const float ra = seg_r_i[a];
                        const float zmin_a = seg_zmin_i[a];
                        const float zmax_a = seg_zmax_i[a];
                        for (uint32_t b = 0; b < bp_cnt_j; ++b) {
                            if (!body_j.is_segment_grown(b)) {
                                continue;
                            }
                            if (zmax_a < seg_zmin_j[b] || zmin_a > seg_zmax_j[b]) {
                                continue;
                            }
                            const float rb = seg_r_j[b];
                            const float cell_sum = ra + rb;
                            Vec3 ca{};
                            Vec3 cb{};
                            closest_points_segments_3d(
                                cap_a0[a], cap_a1[a],
                                rel_root_j + cap_b0[b], rel_root_j + cap_b1[b],
                                ca, cb
                            );
                            const Vec3 diff = cb - ca;
                            const float cdist_sq = diff.length_sq();
                            if (cdist_sq >= cell_sum * cell_sum) {
                                continue;
                            }

                            Vec3 n_c{1.0f, 0.0f, 0.0f};
                            float pen = cell_sum;
                            if (cdist_sq > 1e-8f) {
                                const float cdist = std::sqrt(cdist_sq);
                                n_c = diff * (1.0f / cdist);
                                pen = cell_sum - cdist;
                            } else {
                                n_c = {(eid_i < pool_.id[j]) ? 1.0f : -1.0f, 0.0f, 0.0f};
                            }

                            const float contact_off_a = ra - 0.5f * pen;
                            const float contact_off_b = rb - 0.5f * pen;
                            const Vec3 rel_a = ca + n_c * contact_off_a;
                            const Vec3 rel_b = (cb - rel_root_j) - n_c * contact_off_b;

                            CellContact c{};
                            c.other_dense = j;
                            c.cell_a = static_cast<uint8_t>(a);
                            c.cell_b = static_cast<uint8_t>(b);
                            c.nx = n_c.x;
                            c.ny = n_c.y;
                            c.nz = n_c.z;
                            c.penetration = pen;
                            c.rel_ax = rel_a.x;
                            c.rel_ay = rel_a.y;
                            c.rel_az = rel_a.z;
                            c.rel_bx = rel_b.x;
                            c.rel_by = rel_b.y;
                            c.rel_bz = rel_b.z;

                            insert_contact(pair_contacts.data(), pair_cnt, kMaxContactsPerPair, c);
                        }
                    }

                    for (uint32_t pc = 0; pc < pair_cnt; ++pc) {
                        insert_contact(my_contacts, my_contact_cnt, kMaxContactsPerEntity, pair_contacts[pc]);
                    }
                }
            );

            if (my_contact_cnt > 1U) {
                std::sort(my_contacts, my_contacts + my_contact_cnt, contact_less);
            }
            contact_counts_[i] = my_contact_cnt;

            // 3. Classify 3-tier Adaptive Simulation Activity LOD (immediate Tier-0 promotion on contact/combat/alarm/inspect).
            SimLodTier lod_tier = SimLodTier::Active60Hz;
            if (sim_lod_on) {
                if (is_spore ||
                    (is_dormant_flag && my_contact_cnt == 0U && pool_.touched_entity[i] == 0U &&
                     !manual_ctrl && !is_inspected)) {
                    lod_tier = SimLodTier::DormantOrSpore;
                } else if (my_contact_cnt > 0U ||
                           pool_.touched_entity[i] != 0U ||
                           pool_.touched_rock[i] != 0U ||
                           pool_.latch_type[i] == LatchType::Host ||
                           pool_.latch_type[i] == LatchType::CarryObject ||
                           pool_.stun_ticks[i] > 0U ||
                           pool_.web_ticks[i] > 0U ||
                           manual_ctrl ||
                           is_inspected ||
                           pool_.age_ticks[i] == 0U ||
                           pool_.alarm_level[i] > 0.65f ||
                           pool_.sensed_group_alarm[i] > 0.65f ||
                           (pool_.vision[i].threat_or_prey.target_class != VisionTargetClass::None &&
                            pool_.vision[i].threat_or_prey.distance < 0.18f)) {
                    lod_tier = SimLodTier::Active60Hz;
                } else {
                    lod_tier = SimLodTier::Cruise30Hz;
                }
            }
            pool_.sim_lod_tier[i] = static_cast<uint8_t>(lod_tier);

            // 3B. Staggered 15 Hz long-range perception (refreshed immediately for newborns, contacts, manual/inspected).
            const bool refresh_perception =
                (eff_p_stride == 1U) ||
                manual_ctrl ||
                is_inspected ||
                (pool_.age_ticks[i] == 0U) ||
                (my_contact_cnt > 0U) ||
                (((eid_i + tick_) % eff_p_stride) == 0ULL);

            if (refresh_perception) {
                if (config_.enable_micro_fauna && !is_spore && micro_pool_.count() > 0U) {
                    const float micro_search_r = std::max(sensor_r, 64.0f);
                    const MicroQueryResult mq = micro_pool_.find_nearest_edible(px, py, pz, ang, micro_search_r, config_);
                    pool_.nearest_micro_idx[i] = mq.index;
                    pool_.sensed_micro_dist[i] = (mq.index != kInvalidMicroIdx)
                        ? std::clamp(mq.distance / micro_search_r, 0.0f, 1.0f)
                        : 1.0f;
                    pool_.sensed_micro_ang[i] = (mq.index != kInvalidMicroIdx)
                        ? (mq.rel_yaw / kPi)
                        : 0.0f;
                } else {
                    pool_.nearest_micro_idx[i] = kInvalidMicroIdx;
                    pool_.sensed_micro_dist[i] = 1.0f;
                    pool_.sensed_micro_ang[i] = 0.0f;
                }

                float best_dist_sq = std::numeric_limits<float>::infinity();
                uint32_t best_nb = EntityHandle::kInvalidSlot;
                uint32_t nb_count = 0U;

                const bool social_on = config_.enable_social && !is_spore;
                const float social_r = social_on ? config_.social_radius : 0.0f;
                const float social_r_sq = social_r * social_r;
                const uint32_t my_gid = pool_.group_id[i];
                const uint32_t my_fid = pool_.family_id[i];
                const uint32_t my_sid = pool_.species_id[i];
                const float my_care = social_on ? pool_.traits[i].parental_care : 0.0f;
                uint32_t kin_mate_cnt = 0U;
                float herd_sum_dx = 0.0f;
                float herd_sum_dy = 0.0f;
                float herd_wt_sum = 0.0f;
                float align_sum_x = 0.0f;
                float align_sum_y = 0.0f;
                float max_group_alarm = 0.0f;
                float best_rival_dist_sq = std::numeric_limits<float>::infinity();
                uint32_t best_rival_idx = EntityHandle::kInvalidSlot;
                float best_rival_dom = 0.0f;
                float best_child_dist_sq = std::numeric_limits<float>::infinity();
                float best_child_dx = 0.0f;
                float best_child_dy = 0.0f;
                uint32_t best_child_idx = EntityHandle::kInvalidSlot;

                const float query_r = std::max(sensor_r, social_r);
                if (query_r > 0.0f && !is_spore) {
                    spatial_hash_.query_circle(
                        px, py, query_r, xs, ys, radii, true,
                        [&](uint32_t j, float dx, float dy, float dist_sq) {
                            if (j == i) {
                                return;
                            }
                            const float dz = zs[j] - pz;
                            const float dist3_sq = dist_sq + dz * dz;
                            const float sense_lim = sensor_r + radii[j];
                            if (sensor_r > 0.0f && dist3_sq <= sense_lim * sense_lim) {
                                ++nb_count;
                                if (dist3_sq < best_dist_sq ||
                                    (dist3_sq == best_dist_sq && j < best_nb)) {
                                    best_dist_sq = dist3_sq;
                                    best_nb = j;
                                }
                            }

                            if (social_on && social_r > 0.0f && dist3_sq <= social_r_sq &&
                                (pool_.flags[j] & (kEntityFlagSpore | kEntityFlagDormant)) == 0U) {
                                const bool same_grp = (my_gid != 0U && pool_.group_id[j] == my_gid);
                                const bool same_fam = (my_fid != 0U && pool_.family_id[j] == my_fid);
                                const bool same_sp = (pool_.species_id[j] == my_sid);
                                if (same_grp || same_fam) {
                                    ++kin_mate_cnt;
                                    const float d_xy = std::sqrt(dist_sq);
                                    const float atten = 1.0f - 0.5f * std::min(1.0f, d_xy / std::max(social_r, 1.0f));
                                    const float al = pool_.alarm_level[j] * atten;
                                    if (al > max_group_alarm) {
                                        max_group_alarm = al;
                                    }
                                }
                                if (same_grp) {
                                    const float wt = (pool_.social_role[j] == SocialRole::Alpha) ? 2.0f : 1.0f;
                                    herd_sum_dx += dx * wt;
                                    herd_sum_dy += dy * wt;
                                    herd_wt_sum += wt;
                                    align_sum_x += std::cos(pool_.yaw[j]) * wt;
                                    align_sum_y += std::sin(pool_.yaw[j]) * wt;
                                }
                                if (same_fam && my_care >= 0.30f &&
                                    pool_.social_role[j] == SocialRole::Juvenile &&
                                    pool_.resolve_dense(pool_.family_parent[j]) == i) {
                                    const bool child_needs =
                                        (pool_.alarm_level[j] > 0.25f) ||
                                        (pool_.energy[j] < 0.72f * pool_.max_energy[j]);
                                    if (child_needs &&
                                        (dist3_sq < best_child_dist_sq ||
                                         (dist3_sq == best_child_dist_sq && j < best_child_idx))) {
                                        best_child_dist_sq = dist3_sq;
                                        best_child_dx = dx;
                                        best_child_dy = dy;
                                        best_child_idx = j;
                                    }
                                }
                                if ((same_grp || same_sp) && pool_.social_role[j] != SocialRole::Juvenile &&
                                    (pool_.social_role[j] == SocialRole::Alpha || pool_.dom_drive_cached[j] >= 0.30f)) {
                                    if (dist3_sq < best_rival_dist_sq ||
                                        (dist3_sq == best_rival_dist_sq && j < best_rival_idx)) {
                                        best_rival_dist_sq = dist3_sq;
                                        best_rival_idx = j;
                                        best_rival_dom = pool_.dominance_score[j];
                                    }
                                }
                            }
                        }
                    );
                } else if (is_spore && strict_det && sensor_r > 0.0f) {
                    spatial_hash_.query_circle(
                        px, py, std::max(sensor_r, r_i), xs, ys, radii, true,
                        [&](uint32_t j, float, float, float dist_sq) {
                            if (j == i) return;
                            const float dz = zs[j] - pz;
                            const float dist3_sq = dist_sq + dz * dz;
                            const float sense_lim = sensor_r + radii[j];
                            if (dist3_sq <= sense_lim * sense_lim) {
                                ++nb_count;
                                if (dist3_sq < best_dist_sq || (dist3_sq == best_dist_sq && j < best_nb)) {
                                    best_dist_sq = dist3_sq;
                                    best_nb = j;
                                }
                            }
                        }
                    );
                }

                pool_.nearest_dist_sq[i] = best_dist_sq;
                pool_.nearest_neighbor_dense[i] = best_nb;
                pool_.neighbor_count[i] = nb_count;

                if (social_on && social_r > 0.0f) {
                    bool has_anchor = false;
                    float anc_dx = 0.0f;
                    float anc_dy = 0.0f;

                    if (pool_.social_role[i] == SocialRole::Juvenile) {
                        const uint32_t p = pool_.resolve_dense(pool_.family_parent[i]);
                        if (p != EntityHandle::kInvalidSlot && p != i && p < count) {
                            const Vec2 dp = shortest_delta_vec(
                                {px, py}, {xs[p], ys[p]},
                                config_.world_width, config_.world_height, config_.topology
                            );
                            anc_dx = dp.x;
                            anc_dy = dp.y;
                            has_anchor = true;
                        }
                    }
                    if (!has_anchor && best_child_idx != EntityHandle::kInvalidSlot) {
                        anc_dx = best_child_dx;
                        anc_dy = best_child_dy;
                        has_anchor = true;
                    }
                    if (!has_anchor && herd_wt_sum > 0.0f) {
                        anc_dx = herd_sum_dx / herd_wt_sum;
                        anc_dy = herd_sum_dy / herd_wt_sum;
                        has_anchor = true;
                    }
                    if (!has_anchor && my_gid != 0U) {
                        const uint32_t a = pool_.resolve_dense(pool_.group_alpha[i]);
                        if (a != EntityHandle::kInvalidSlot && a != i && a < count) {
                            const Vec2 da = shortest_delta_vec(
                                {px, py}, {xs[a], ys[a]},
                                config_.world_width, config_.world_height, config_.topology
                            );
                            anc_dx = da.x;
                            anc_dy = da.y;
                            has_anchor = true;
                        }
                    }

                    if (has_anchor) {
                        const float ad = std::hypot(anc_dx, anc_dy);
                        pool_.sensed_social_ang[i] = (ad > 1e-4f)
                            ? (wrap_angle(std::atan2(anc_dy, anc_dx) - ang) / kPi)
                            : 0.0f;
                        pool_.sensed_social_dist[i] = std::clamp(ad / social_r, 0.0f, 1.0f);
                    } else {
                        pool_.sensed_social_ang[i] = 0.0f;
                        pool_.sensed_social_dist[i] = 1.0f;
                    }
                    pool_.sensed_kin_density[i] = std::min(1.0f, static_cast<float>(kin_mate_cnt) / 6.0f);
                    const float alen = std::hypot(align_sum_x, align_sum_y);
                    pool_.sensed_herd_align_dir[i] = (alen > 1e-4f)
                        ? Vec2{align_sum_x / alen, align_sum_y / alen}
                        : Vec2{0.0f, 0.0f};
                    pool_.sensed_group_alarm[i] = std::clamp(max_group_alarm, 0.0f, 1.0f);
                    pool_.sensed_dom_diff[i] = (best_rival_idx != EntityHandle::kInvalidSlot)
                        ? std::tanh((best_rival_dom - pool_.dominance_score[i]) * 0.25f)
                        : 0.0f;

                    EntityHandle tgt_h = pool_.pack_target[i];
                    uint32_t tgt_idx = pool_.resolve_dense(tgt_h);
                    if ((tgt_idx == EntityHandle::kInvalidSlot || tgt_idx == i || tgt_idx >= count) && my_gid != 0U) {
                        const uint32_t a = pool_.resolve_dense(pool_.group_alpha[i]);
                        if (a != EntityHandle::kInvalidSlot && a < count) {
                            tgt_idx = pool_.resolve_dense(pool_.pack_target[a]);
                        }
                    }
                    if (tgt_idx != EntityHandle::kInvalidSlot && tgt_idx != i && tgt_idx < count) {
                        const Vec2 dtgt = shortest_delta_vec(
                            {px, py}, {xs[tgt_idx], ys[tgt_idx]},
                            config_.world_width, config_.world_height, config_.topology
                        );
                        const float td = std::hypot(dtgt.x, dtgt.y);
                        if (td > 1e-4f && td <= 2.5f * social_r) {
                            pool_.sensed_pack_target_ang[i] = wrap_angle(std::atan2(dtgt.y, dtgt.x) - ang) / kPi;
                        } else {
                            pool_.sensed_pack_target_ang[i] = 0.0f;
                        }
                    } else {
                        pool_.sensed_pack_target_ang[i] = 0.0f;
                    }
                } else {
                    pool_.sensed_social_ang[i] = 0.0f;
                    pool_.sensed_social_dist[i] = 1.0f;
                    pool_.sensed_kin_density[i] = 0.0f;
                    pool_.sensed_dom_diff[i] = 0.0f;
                    pool_.sensed_pack_target_ang[i] = 0.0f;
                    pool_.sensed_group_alarm[i] = 0.0f;
                    pool_.sensed_herd_align_dir[i] = Vec2{0.0f, 0.0f};
                }

                // 3C. 3-Slot 3D Eye directional vision cones (immediate O(1) early-out when mask_eye_count == 0).
                pool_.vision[i] = compute_entity_vision(i, root_pos, q_i, pool_.sensed_kin_density[i]);
            }

            // 3D. Acoustic / vibration stealth sensing: O(1) immediate zero when acoustics_.count() == 0;
            //     coarse 128u acoustic cells keep full 60 Hz sensing <0.15 ms across 100k organisms so 1-tick calls never drop.
            if (!is_spore && lod_tier != SimLodTier::DormantOrSpore && acoustics_.count() > 0U) {
                const bool listener_underwater = (pz < sea_z);
                const bool has_ear = EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Ear);
                AcousticSenseResult snd = acoustics_.sense(
                    px, py, pz, ang, listener_underwater,
                    eid_i, pool_.species_id[i], pool_.group_id[i], pool_.family_id[i],
                    has_ear ? 2.5f : 1.0f, config_
                );
                if (!has_ear && snd.intensity > 0.0f) {
                    snd.rel_ang = std::round(snd.rel_ang * 4.0f) * 0.25f;
                }
                pool_.sensed_sound_intensity[i] = snd.intensity;
                pool_.sensed_sound_ang[i] = snd.rel_ang;
                pool_.sensed_sound_pitch[i] = snd.pitch;
                pool_.sensed_sound_is_kin[i] = snd.is_kin;
            } else {
                pool_.sensed_sound_intensity[i] = 0.0f;
                pool_.sensed_sound_ang[i] = 0.0f;
                pool_.sensed_sound_pitch[i] = 0.0f;
                pool_.sensed_sound_is_kin[i] = 0.0f;
            }

            // 4. Sparse Plastic CTRNN + Homeostatic Drives execution (adaptive rate by SimLodTier).
            ActuatorState act = pool_.actuators[i];
            if (!manual_ctrl) {
                if (!is_spore) {
                    uint32_t b_stride = 1U;
                    if (lod_tier == SimLodTier::Cruise30Hz) {
                        b_stride = eff_brain_stride;
                    } else if (lod_tier == SimLodTier::DormantOrSpore) {
                        b_stride = 4U;
                    }
                    if (b_stride == 1U || pool_.age_ticks[i] == 0U || (((eid_i + tick_) % b_stride) == 0ULL)) {
                        const auto sensors = build_sensor_inputs(i, cos_a, sin_a);
                        const BrainDriveContext dctx = build_drive_context(i, sensors);
                        std::array<float, kBrainOutputCount> outputs{};
                        step_brain(
                            pool_.brain[i],
                            sensors,
                            dctx,
                            dt * static_cast<float>(b_stride),
                            pool_.brain_state[i],
                            outputs,
                            nullptr,
                            true,
                            !strict_det
                        );
                        act = actuators_from_brain_outputs(outputs);
                        pool_.actuators[i] = act;
                    }
                } else {
                    act = ActuatorState{};
                    pool_.actuators[i] = act;
                }
            }

            // Mirror pheromone emission intent into scratch fields for inspectability.
            pool_.emit_pheromone_0[i] = clamp_finite(act.pheromone_emit[0], 0.0f, 1.0f);
            pool_.emit_pheromone_1[i] = clamp_finite(act.pheromone_emit[1], 0.0f, 1.0f);
            pool_.emit_pheromone_2[i] = clamp_finite(act.pheromone_emit[2], 0.0f, 1.0f);
        }
    });

    // ========================================================================
    // Pass 1B (Parallel, strictly per-entity i, zero cross-entity reads):
    //   5. CPG gait phase advancement + previous/current 3D FK segment poses
    //   6. Articulated Limb-Impulse Ground Contact (walking, hopping, cliff friction, limping)
    //   7. Hydrodynamics (fin-face drag, oscillating-foil sculling thrust, buoyancy, righting)
    // ========================================================================
    const float safe_dt = std::max(dt, 1e-4f);
    const float max_k_ground = 0.28f / (safe_dt * safe_dt);
    const float k_ground = std::min(155.0f, max_k_ground);
    const float c_ground = std::min(24.0f, 0.50f / safe_dt);
    const float kp_ang = std::min(28.0f, 0.22f / (safe_dt * safe_dt));
    const float kd_ang = std::min(7.5f, 0.45f / safe_dt);

    thread_pool_.parallel_for(0, count, 64, [&](size_t begin, size_t end) {
        for (size_t idx_s = begin; idx_s < end; ++idx_s) {
            const uint32_t i = static_cast<uint32_t>(idx_s);
            const float px = xs[i];
            const float py = ys[i];
            const float pz = zs[i];
            const float yaw_i = pool_.yaw[i];
            const float pitch_i = pool_.pitch[i];
            const float roll_i = pool_.roll[i];
            const float cos_a = std::cos(yaw_i);
            const float sin_a = std::sin(yaw_i);
            const Vec3 root_pos{px, py, pz};
            const Quat q_root = Quat::from_euler_yxz(yaw_i, pitch_i, roll_i);
            const Vec3 v_torso{pool_.vx[i], pool_.vy[i], pool_.vz[i]};
            const Vec3 w_world = Vec3{0.0f, 0.0f, 1.0f} * pool_.omega_yaw[i] +
                                 q_root.right() * pool_.omega_pitch[i] +
                                 q_root.forward() * pool_.omega_roll[i];

            const uint8_t ent_flags = pool_.flags[i];
            const bool is_spore = (ent_flags & kEntityFlagSpore) != 0U;
            const bool manual_ctrl = (ent_flags & kEntityFlagManualControl) != 0U;
            const ActuatorState& act = pool_.actuators[i];
            const float raw_drive = (std::abs(act.gait_drive) > 1e-6f || !manual_ctrl) ? act.gait_drive : act.thrust;
            const bool is_stunned = (pool_.stun_ticks[i] > 0U);
            const float stun_scale = is_stunned ? 0.15f : 1.0f;
            float drive_cmd = clamp_finite(raw_drive, -1.0f, 1.0f) * stun_scale;
            float turn_cmd = clamp_finite(act.turn, -1.0f, 1.0f) * stun_scale;
            const float pitch_jump_cmd = clamp_finite(act.pitch_jump, -1.0f, 1.0f) * stun_scale;
            const float limb_act_cmd = clamp_finite(act.limb_action, -1.0f, 1.0f) * stun_scale;
            const bool eff_dormant = (!is_spore) && act.want_dormant;

            const BodyBlueprint& bp_i = pool_.blueprint[i];
            BodyState& body_i = pool_.body[i];
            const PhysiologyTraits& tr = pool_.traits[i];

            // Hybrid social steering modulation (strictly skipped for manual-control entities and hazards).
            if (config_.enable_social && !manual_ctrl && !is_spore && !eff_dormant &&
                pool_.sensed_slope_fwd[i] < 0.45f) {
                float social_turn = 0.0f;
                float social_drive = 0.0f;

                if (pool_.social_role[i] == SocialRole::Juvenile &&
                    pool_.is_alive(pool_.family_parent[i]) &&
                    pool_.sensed_social_dist[i] > 0.14f) {
                    social_turn += 0.55f * std::clamp(pool_.sensed_social_ang[i] * 2.2f, -1.0f, 1.0f);
                    if (drive_cmd < 0.55f) {
                        social_drive += (0.55f - drive_cmd) * 0.65f;
                    }
                } else if (pool_.group_id[i] != 0U && tr.sociability >= 0.28f && act.social_cohesion > 0.10f) {
                    const float coh = tr.sociability * std::clamp(act.social_cohesion, 0.0f, 1.0f);
                    if (pool_.sensed_social_dist[i] > 0.35f) {
                        social_turn += 0.38f * coh * std::clamp(pool_.sensed_social_ang[i] * 2.0f, -1.0f, 1.0f);
                    }
                    const Vec2 adir = pool_.sensed_herd_align_dir[i];
                    if (adir.x * adir.x + adir.y * adir.y > 0.25f) {
                        const float align_diff = wrap_angle(std::atan2(adir.y, adir.x) - yaw_i);
                        social_turn += 0.22f * coh * std::clamp(align_diff, -1.0f, 1.0f);
                    }
                }

                if (pool_.alarm_level[i] > 0.35f && tr.diet < 0.45f) {
                    if (drive_cmd < 0.85f) {
                        social_drive += (0.85f - drive_cmd) * 0.65f;
                    }
                }

                if (tr.diet >= 0.55f && tr.pack_coordination >= 0.30f &&
                    std::abs(pool_.sensed_pack_target_ang[i]) > 0.001f) {
                    const float flank_sign = ((pool_.id[i] & 1ULL) != 0ULL) ? 1.0f : -1.0f;
                    const float flank_off = (pool_.sensed_kin_density[i] > 0.0f) ? (flank_sign * 0.11f) : 0.0f;
                    const float tgt_ang = std::clamp(pool_.sensed_pack_target_ang[i] + flank_off, -1.0f, 1.0f);
                    social_turn += 0.40f * tr.pack_coordination * std::clamp(tgt_ang * 2.0f, -1.0f, 1.0f);
                }

                turn_cmd = std::clamp(turn_cmd + std::clamp(social_turn, -0.65f, 0.65f), -1.0f, 1.0f);
                drive_cmd = std::clamp(drive_cmd + std::clamp(social_drive, -0.35f, 0.45f), -1.0f, 1.0f);
            }
            const uint32_t bp_cnt_i = bp_i.count;
            const float m = pool_.mass[i];
            const float core_r = std::max(0.5f, segment_bounding_radius(bp_i.segments[0]));
            const float core_rz = std::max(0.5f, bp_i.segments[0].radius_y);
            const float water_blend = compute_water_blend(pz, sea_z, core_r);
            const float terr_z = fields_.sample_height(px, py);
            const Vec3 n_terr = fields_.sample_normal(px, py);
            const Vec2 flow{pool_.sensed_flow_x[i], pool_.sensed_flow_y[i]};

            // Advance CPG gait oscillator phase continuously so non-integer cpg_freq_mult values
            // never suffer 2*pi wrap discontinuities; evaluate sweep velocity on exact unwrapped delta.
            const float gait_effort = std::max(std::abs(drive_cmd), 0.60f * std::abs(turn_cmd));
            const float d_phase = (!eff_dormant && !is_spore && gait_effort > 0.02f)
                ? (6.5f * (0.35f + 0.65f * gait_effort) * dt)
                : 0.0f;
            const float old_phase = pool_.gait_phase[i];
            const float unwrapped_phase = old_phase + d_phase;
            constexpr float kPhaseWrapPeriod = 1000.0f * kTwoPi;
            float stored_phase = unwrapped_phase;
            if (stored_phase > kPhaseWrapPeriod) {
                stored_phase -= kPhaseWrapPeriod;
            } else if (stored_phase < -kPhaseWrapPeriod) {
                stored_phase += kPhaseWrapPeriod;
            }
            next_gait_phase_[i] = stored_phase;

            // Evaluate previous -> current 3D segment world poses for exact stateless sweep velocities.
            const float eval_drive = (eff_dormant || is_spore) ? 0.0f : drive_cmd;
            const float eval_turn = (eff_dormant || is_spore) ? 0.0f : turn_cmd;
            const float eval_pj = (eff_dormant || is_spore) ? 0.0f : pitch_jump_cmd;
            const float eval_la = (eff_dormant || is_spore) ? 0.0f : limb_act_cmd;
            const SimLodTier lod_tier = static_cast<SimLodTier>(pool_.sim_lod_tier[i]);

            // Tier 2 (DormantOrSpore) & non-refresh Tier 1 (Cruise30Hz) fast-paths:
            // preserve 60 Hz gravity, buoyancy, water current, Core ground support, and upright righting
            // while avoiding redundant 24-segment FK & per-segment terrain/hydro/aero sweeps.
            const bool do_full_fk =
                (lod_tier == SimLodTier::Active60Hz) ||
                ((lod_tier == SimLodTier::Cruise30Hz) &&
                 (eff_fk_stride == 1U || pool_.age_ticks[i] == 0U || (((pool_.id[i] + tick_) % eff_fk_stride) == 0ULL)));

            if (!do_full_fk) {
                Vec3 f_tot{};
                Vec3 tau_world{};
                float m_burn = 0.0f;

                // Gravity & Archimedes buoyancy at full 60 Hz.
                f_tot.z -= m * config_.gravity;
                if (water_blend > 0.0f) {
                    const float buoy_scale = config_.buoyancy_strength / 115.0f;
                    const float target_buoy_ratio = 1.0f + 0.35f * tr.buoyancy_bias;
                    f_tot.z += m * config_.gravity * target_buoy_ratio * buoy_scale * water_blend;
                }

                if (lod_tier == SimLodTier::Cruise30Hz) {
                    // Rotate cached body-frame propulsion & limb support into current 60 Hz world frame.
                    f_tot += q_root.rotate_vec(pool_.cached_prop_force_local[i]);
                    tau_world += q_root.rotate_vec(pool_.cached_prop_torque_local[i]);
                    m_burn = pool_.cached_prop_burn[i];
                } else {
                    pool_.limb_contact_frac[i] = (root_pos.z <= terr_z + core_rz + 0.65f) ? 1.0f : 0.0f;
                }

                // Core terrain support guard so Tier-1/2 bodies never dip below rising terrain on odd ticks.
                const float core_pen = (terr_z + core_rz) - root_pos.z;
                if (core_pen > 0.0f && (lod_tier == SimLodTier::DormantOrSpore || pool_.limb_contact_frac[i] < 0.05f)) {
                    const float vn = v_torso.dot(n_terr);
                    const float fn = std::max(0.0f, (k_ground * core_pen - c_ground * vn) * m);
                    const bool has_grip_c = EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Grip);
                    const float mu_s = has_grip_c ? 0.85f : 0.42f;
                    const float sl = fields_.sample_slope(px, py);
                    const float horiz_push = fn * sl;
                    const float max_static = fn * mu_s * std::max(0.05f, n_terr.z) * (1.0f - 0.5f * water_blend);
                    const float horiz_scale = (horiz_push > max_static && horiz_push > 1e-6f)
                        ? ((horiz_push - max_static) / horiz_push)
                        : 0.0f;
                    f_tot += Vec3{n_terr.x * fn * horiz_scale, n_terr.y * fn * horiz_scale, n_terr.z * fn};
                }

                const float flow_env = is_spore ? 1.5f : (0.10f + 0.90f * water_blend);
                const float flow_couple = flow_drag * flow_env;
                f_tot.x += (flow.x - v_torso.x) * flow_couple * m;
                f_tot.y += (flow.y - v_torso.y) * flow_couple * m;

                const Vec3 fwd_xy{cos_a, sin_a, 0.0f};
                const float land_pitch = std::clamp(
                    std::atan2(-fwd_xy.dot(n_terr), std::max(0.20f, n_terr.z)),
                    -0.75f, 0.75f
                );
                const float water_pitch = (eff_dormant || is_spore) ? 0.0f : (0.45f * pitch_jump_cmd);
                float target_pitch = land_pitch * (1.0f - water_blend) + water_pitch * water_blend;

                const Vec3 right_xy{sin_a, -cos_a, 0.0f};
                const float land_roll = std::clamp(
                    std::atan2(right_xy.dot(n_terr), std::max(0.20f, n_terr.z)),
                    -0.55f, 0.55f
                );
                const float water_roll = (eff_dormant || is_spore) ? 0.0f : (-0.25f * turn_cmd);
                float target_roll = land_roll * (1.0f - water_blend) + water_roll * water_blend;

                const float alt_above_surf = pz - std::max(terr_z, sea_z);
                const bool has_true_wings = EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Wing);
                if (pool_.limb_contact_frac[i] < 0.01f && alt_above_surf > core_rz + 4.5f &&
                    water_blend < 0.20f && (has_true_wings || body_i.total_wing_area > 2.0f)) {
                    target_pitch = (eff_dormant || is_spore) ? 0.0f : std::clamp(0.32f * pitch_jump_cmd, -0.55f, 0.55f);
                    target_roll = (eff_dormant || is_spore) ? 0.0f : std::clamp(-0.50f * turn_cmd, -0.65f, 0.65f);
                }

                const float ix_body = std::max(0.5f, body_i.inertia_diag.x);
                const float iy_body = std::max(0.5f, body_i.inertia_diag.y);
                const float right_pitch = (kp_ang * (target_pitch - pitch_i) - kd_ang * pool_.omega_pitch[i]) * iy_body;
                const float right_roll = (kp_ang * (target_roll - roll_i) - kd_ang * pool_.omega_roll[i]) * ix_body;

                pool_.force_x[i] = f_tot.x;
                pool_.force_y[i] = f_tot.y;
                pool_.force_z[i] = f_tot.z;
                pool_.torque_yaw[i] = tau_world.z;
                pool_.torque_pitch[i] = tau_world.dot(q_root.right()) + right_pitch;
                pool_.torque_roll[i] = tau_world.dot(q_root.forward()) + right_roll;
                pool_.muscle_energy_burn[i] = m_burn;
                continue;
            }

            SegmentWorldWorkspace world_poses{};
            evaluate_segment_sweep_poses(
                body_i, bp_i, root_pos, q_root,
                old_phase, unwrapped_phase,
                eval_drive, eval_turn, eval_pj, eval_la, water_blend, dt,
                world_poses
            );

            // Pre-scan ground contact counts for mass-normalized limb support & hopping.
            constexpr float kFootMargin = 0.65f;
            uint32_t support_cnt = 0U;
            uint32_t total_limbs = 0U;
            uint32_t contact_limbs = 0U;
            uint32_t hop_contact_limbs = 0U;
            for (uint32_t k = 0; k < bp_cnt_i; ++k) {
                if (!body_i.is_segment_grown(k)) {
                    continue;
                }
                const SegmentGene& seg = bp_i.segments[k];
                const Vec3 p_tip = (k == 0U) ? root_pos : world_poses[k].tip_pos;
                const float tip_r = (k == 0U) ? core_rz : segment_bounding_radius(seg);
                const float tz = fields_.sample_height(p_tip.x, p_tip.y);
                const float pen = (tz + tip_r) - p_tip.z;
                if (pen > 0.0f) {
                    ++support_cnt;
                }
                if (k >= 1U) {
                    const bool is_limb = (seg.type == OrganType::Muscle) ||
                                         (seg.type == OrganType::Grip) ||
                                         segment_is_leg_like(seg);
                    if (is_limb) {
                        ++total_limbs;
                        if (pen > -kFootMargin) {
                            ++contact_limbs;
                            const bool is_hop_seg = (seg.gp_channel == 1U) ||
                                (seg.parent_idx > 0 &&
                                 bp_i.segments[static_cast<uint32_t>(seg.parent_idx)].gp_channel == 1U);
                            if (is_hop_seg) {
                                ++hop_contact_limbs;
                            }
                        }
                    }
                }
            }
            const bool core_near_ground = (root_pos.z <= terr_z + core_rz + kFootMargin);
            pool_.limb_contact_frac[i] = (total_limbs > 0U)
                ? (static_cast<float>(contact_limbs) / static_cast<float>(total_limbs))
                : (core_near_ground ? 1.0f : 0.0f);

            Vec3 f_tot{};
            Vec3 tau_world{};
            float m_burn = 0.0f;
            const bool has_grip = body_i.type_counts[static_cast<uint8_t>(OrganType::Grip)] > 0U;
            const float mu_static = has_grip ? 0.85f : 0.42f;

            // Gravity & Archimedes buoyancy.
            Vec3 f_env{};
            f_env.z -= m * config_.gravity;
            if (water_blend > 0.0f) {
                const float buoy_scale = config_.buoyancy_strength / 115.0f;
                const float target_buoy_ratio = 1.0f + 0.35f * tr.buoyancy_bias;
                f_env.z += m * config_.gravity * target_buoy_ratio * buoy_scale * water_blend;
            }
            f_tot += f_env;

            const float support_div = static_cast<float>(std::max<uint32_t>(1U, support_cnt));
            const float limb_div = static_cast<float>(std::max<uint32_t>(1U, contact_limbs));
            const float hop_div = static_cast<float>(std::max<uint32_t>(1U, hop_contact_limbs));
            const float max_trac_k = std::min(16.0f, 0.35f / safe_dt);
            const float core_rx = std::max(0.5f, bp_i.segments[0].radius_x);

            for (uint32_t k = 0; k < bp_cnt_i; ++k) {
                if (!body_i.is_segment_grown(k)) {
                    continue;
                }
                const SegmentGene& seg = bp_i.segments[k];
                const SegmentPose& pose = body_i.poses[k];
                const SegmentWorldPose& wpose = world_poses[k];
                const float seg_r = (bp_cnt_i == 1U) ? body_i.bounding_radius : segment_bounding_radius(seg);
                const Vec3 p_tip = (k == 0U) ? root_pos : wpose.tip_pos;
                const float tip_r = (k == 0U) ? core_rz : seg_r;
                const Vec3 r_tip = p_tip - root_pos;
                const Vec3 v_sweep = wpose.tip_vel;
                const bool has_cpg = (k >= 1U) && ((std::abs(seg.cpg_amp_yaw) + std::abs(seg.cpg_amp_pitch)) >= 0.05f);

                // A. Ground contact: spring-damper support + Coulomb static friction cone + limb-sweep traction + hopping.
                const float tz = fields_.sample_height(p_tip.x, p_tip.y);
                const float pen = (tz + tip_r) - p_tip.z;
                if (pen > -kFootMargin) {
                    const Vec3 nt = fields_.sample_normal(p_tip.x, p_tip.y);
                    const float sl = fields_.sample_slope(p_tip.x, p_tip.y);

                    if (pen > 0.0f) {
                        const Vec3 v_tip_body = v_torso + w_world.cross(r_tip);
                        const float vn = v_tip_body.dot(nt);
                        const float fn = std::max(0.0f, (k_ground * pen - c_ground * vn) * (m / support_div));
                        // Coulomb static friction cone: cancels horizontal slope push up to mu_static * nt.z * fn;
                        // steep cliffs (sl > mu_static * nt.z) exceed static friction and slide downhill!
                        const float horiz_push = fn * sl;
                        const float max_static = fn * mu_static * std::max(0.05f, nt.z) * (1.0f - 0.5f * water_blend);
                        const float horiz_scale = (horiz_push > max_static && horiz_push > 1e-6f)
                            ? ((horiz_push - max_static) / horiz_push)
                            : 0.0f;
                        const Vec3 f_react{nt.x * fn * horiz_scale, nt.y * fn * horiz_scale, nt.z * fn};
                        f_tot += f_react;
                        // Pitch/roll support torque from vertical support using side-consistent lateral stance
                        // so inward-curling lower shins never invert roll into a tipping feedback loop.
                        const int8_t sup_side = body_i.segment_side[k];
                        float sup_y_local = pose.local_tip.y;
                        if (sup_side > 0) {
                            sup_y_local = std::clamp(pose.local_tip.y, 0.35f * core_rx, 1.15f * core_rx);
                        } else if (sup_side < 0) {
                            sup_y_local = std::clamp(pose.local_tip.y, -1.15f * core_rx, -0.35f * core_rx);
                        }
                        const Vec3 r_sup = (k == 0U)
                            ? r_tip
                            : q_root.rotate_vec({pose.local_tip.x, sup_y_local, pose.local_tip.z});
                        const Vec3 tau_sup = r_sup.cross(f_react) * 0.18f;
                        tau_world.x += tau_sup.x;
                        tau_world.y += tau_sup.y;
                    }

                    if (k >= 1U && !eff_dormant && !is_spore && has_cpg && (1.0f - water_blend) > 0.05f) {
                        const float c_wt = std::clamp((pen + kFootMargin) / (2.0f * kFootMargin), 0.15f, 1.0f);
                        const Vec3 fwd_tan = (q_root.forward() - nt * q_root.forward().dot(nt)).normalized({cos_a, sin_a, 0.0f});
                        const Vec3 v_body_tan = (v_torso + w_world.cross(r_tip));
                        const Vec3 v_body_slip = v_body_tan - nt * v_body_tan.dot(nt);
                        const Vec3 v_sweep_tan = v_sweep - nt * v_sweep.dot(nt);
                        const float sweep_fwd = v_sweep_tan.dot(fwd_tan);
                        const Vec3 v_eff_slip = v_body_slip + fwd_tan * sweep_fwd;
                        const float slope_trac = (seg.type == OrganType::Grip)
                            ? std::clamp(1.15f - 0.30f * sl, 0.65f, 1.15f)
                            : std::clamp(1.0f - 1.75f * std::max(0.0f, sl - 0.20f), 0.04f, 1.0f);
                        const float shape_eff = (seg.type == OrganType::Grip)
                            ? 1.35f
                            : (segment_is_leg_like(seg) ? 1.45f : (segment_is_fin_like(seg) ? 0.30f : 0.85f));
                        const float land_wt = 1.0f - 0.70f * water_blend;
                        const float k_trac = max_trac_k * (m / limb_div) * c_wt * slope_trac * shape_eff * land_wt;
                        const float max_f = m * config_.gravity * 2.5f * slope_trac * shape_eff / limb_div;
                        const Vec3 f_trac = clamp_vec3_mag(-v_eff_slip * k_trac, max_f);
                        f_tot += f_trac;
                        // Apply side-consistent stance-width yaw leverage from forward/backward stride force:
                        // drives clean differential steering (including in-place pivot) and severed-limb
                        // limping without bipedal stride whip or inward-curling shin sign inversion.
                        const float f_fwd_scalar = f_trac.dot(fwd_tan);
                        const Vec3 f_trac_fwd = fwd_tan * f_fwd_scalar;
                        const Vec3 f_trac_lat = f_trac - f_trac_fwd;
                        const Vec3 tau_fwd = r_tip.cross(f_trac_fwd);
                        const Vec3 tau_lat = r_tip.cross(f_trac_lat);
                        const int8_t seg_side = body_i.segment_side[k];
                        float eff_y_local = pose.local_tip.y;
                        if (seg_side > 0) {
                            eff_y_local = std::clamp(pose.local_tip.y, 0.45f * core_rx, 1.10f * core_rx);
                        } else if (seg_side < 0) {
                            eff_y_local = std::clamp(pose.local_tip.y, -1.10f * core_rx, -0.45f * core_rx);
                        }
                        const float yaw_from_fwd = -eff_y_local * f_fwd_scalar;
                        // Damp bipedal anti-phase stride yaw oscillation proportionally when moving straight,
                        // while preserving full torque for differential steering and asymmetric severed limbs.
                        tau_world.x += (tau_fwd.x + tau_lat.x) * 0.20f;
                        tau_world.y += (tau_fwd.y + tau_lat.y) * 0.20f;
                        tau_world.z += yaw_from_fwd * 0.45f + tau_lat.z * 0.25f;

                        // Pounce / hop impulse on gp_channel == 1 limb chains when grounded on land.
                        const bool is_hop_seg = (seg.gp_channel == 1U) ||
                            (seg.parent_idx > 0 &&
                             bp_i.segments[static_cast<uint32_t>(seg.parent_idx)].gp_channel == 1U);
                        if (pitch_jump_cmd > 0.25f && is_hop_seg && pen > -kFootMargin &&
                            (1.0f - water_blend) > 0.35f && v_torso.z < 18.0f) {
                            const float hop_f = pitch_jump_cmd * m * config_.gravity * 3.0f * slope_trac / hop_div;
                            f_tot += nt * hop_f + fwd_tan * (hop_f * 0.35f);
                            m_burn += pitch_jump_cmd * config_.muscle_energy_cost * 0.45f;
                        }
                    }
                }

                // B. Hydrodynamics: submerged fin-face drag + oscillating-foil sculling thrust.
                if (k >= 1U) {
                    const Vec3 p_mid = wpose.mid_pos();
                    const float seg_sub = std::clamp(
                        (sea_z - p_mid.z + seg_r) / std::max(2.0f * seg_r, 0.5f),
                        0.0f, 1.0f
                    );
                    if (seg_sub > 0.01f) {
                        const Vec3 r_mid = p_mid - root_pos;
                        const bool horiz_fin = (seg.radius_x >= seg.radius_y);
                        const Vec3 n_fin = horiz_fin ? wpose.world_orient.up() : (-wpose.world_orient.right());
                        const float a_broad = seg.length * 2.0f * std::max(seg.radius_x, seg.radius_y);
                        const Vec3 v_water{flow.x, flow.y, 0.0f};
                        const Vec3 v_body_rel = (v_torso + w_world.cross(r_mid)) - v_water;
                        const float vn_body = v_body_rel.dot(n_fin);
                        const float vn_sweep = (v_sweep * 0.65f).dot(n_fin);
                        const float vn_tot = vn_body + vn_sweep;
                        const float drag_k = std::min(0.065f * a_broad * seg_sub, 0.20f * m / safe_dt);
                        const float nl_gain = 0.40f + 0.08f * std::min(std::abs(vn_tot), 40.0f);
                        const Vec3 f_keel = -n_fin * (drag_k * vn_body * nl_gain);
                        const Vec3 f_sweep_face = -n_fin * (drag_k * vn_sweep * nl_gain);
                        f_tot += f_keel + f_sweep_face;
                        // Weathervane keel drag always stabilizes; centerline tail sweep yaw wiggle is
                        // carangiform-damped while lateral fins exert full steering/asymmetry torque.
                        const float sweep_tau_scale = (body_i.segment_side[k] == 0) ? 0.08f : 0.55f;
                        tau_world += r_mid.cross(f_keel) * 0.55f + r_mid.cross(f_sweep_face) * sweep_tau_scale;

                        if (!eff_dormant && !is_spore && has_cpg) {
                            const float v_sweep_perp = std::abs(v_sweep.dot(n_fin));
                            const float fin_area = segment_fin_area(seg);
                            const int8_t seg_side = body_i.segment_side[k];
                            float seg_drive = drive_cmd;
                            if (seg_side > 0) {
                                seg_drive = std::clamp(drive_cmd - 0.85f * turn_cmd, -1.0f, 1.0f);
                            } else if (seg_side < 0) {
                                seg_drive = std::clamp(drive_cmd + 0.85f * turn_cmd, -1.0f, 1.0f);
                            }
                            const float dir_sign = (seg_drive >= 0.0f) ? 1.0f : -1.0f;
                            const float thrust_mag = std::min(0.115f * seg_sub * fin_area * v_sweep_perp, m * 85.0f);
                            const Vec3 f_scull = q_root.forward() * (dir_sign * thrust_mag);
                            f_tot += f_scull;
                            if (seg_side != 0) {
                                tau_world += r_mid.cross(f_scull) * 0.85f;
                            }

                            // Centerline caudal tail rudder steering torque.
                            if (seg_side == 0 && pose.local_mid().x < -0.5f && std::abs(turn_cmd) > 1e-4f) {
                                tau_world.z += turn_cmd * seg_sub * fin_area * (1.15f + 0.10f * v_sweep_perp);
                            }

                            // Hydrofoil pitch/dive lift on gp_channel == 1 fins.
                            if (seg.gp_channel == 1U && std::abs(pitch_jump_cmd) > 0.02f) {
                                const float lift_f = pitch_jump_cmd * seg_sub * a_broad * 0.65f;
                                f_tot += q_root.up() * lift_f;
                                tau_world += q_root.right() * (pitch_jump_cmd * seg_sub * a_broad * 1.35f);
                            }
                        }
                    }

                    // B2. Emergent 3D Aerodynamics: gliding airfoil lift/damping, updraft soaring,
                    //     and flapping CPG lift/thrust/rudder for winged (or airborne proto-gliding) segments.
                    const float air_frac = 1.0f - seg_sub;
                    const float wing_area = segment_wing_area(seg);
                    const bool is_true_wing = (seg.type == OrganType::Wing);
                    const bool airborne_body = (pool_.limb_contact_frac[i] < 0.01f) &&
                                               (pen <= -kFootMargin) &&
                                               ((pz - std::max(terr_z, sea_z)) > (core_rz + 5.0f)) &&
                                               (water_blend < 0.20f);
                    if (air_frac > 0.01f && wing_area > 0.1f && (is_true_wing || airborne_body)) {
                        const Vec3 r_mid = p_mid - root_pos;
                        const Vec3 n_wing = wpose.world_orient.up();
                        const int8_t seg_side = body_i.segment_side[k];
                        const bool is_tail_stab = (seg_side == 0 && pose.local_mid().x < -0.5f);
                        const float local_updraft = pool_.sensed_updraft[i];
                        const Vec2 aero_wind = config_.enable_weather
                            ? fields_.sample_wind(px, py, pz)
                            : Vec2{0.0f, 0.0f};
                        const Vec3 v_air{aero_wind.x, aero_wind.y, local_updraft * 34.0f * config_.aero_updraft_scale};
                        const Vec3 v_wing_rel = (v_torso + w_world.cross(r_mid)) - v_air;
                        const float v_fwd = std::max(0.0f, v_wing_rel.dot(q_root.forward()));
                        const float vn_air = v_wing_rel.dot(n_wing);

                        // Helper to apply aerodynamic torque: preserve full roll & yaw authority
                        // (so asymmetric wing damage induces roll and differential flapping steers)
                        // while damping pitch moment from minor fore/aft CoM offsets.
                        auto add_aero_torque = [&](const Vec3& f_vec, float scale) noexcept {
                            const Vec3 raw_tau = r_mid.cross(f_vec);
                            const Vec3 f_ax = q_root.forward();
                            const Vec3 r_ax = q_root.right();
                            const float t_roll = raw_tau.dot(f_ax) * scale;
                            const float t_pitch = raw_tau.dot(r_ax) * (scale * 0.16f);
                            tau_world += f_ax * t_roll + r_ax * t_pitch;
                            tau_world.z += raw_tau.z * scale;
                        };

                        // 1. Gliding airfoil lift + vertical aerodynamic damping + glide-slope forward conversion
                        if (config_.aero_lift_scale > 0.0f) {
                            const float pj_bias = (seg.gp_channel == 1U && !eff_dormant && !is_spore)
                                ? pitch_jump_cmd
                                : 0.0f;
                            const float aoa_term = std::clamp(vn_air / std::max(v_fwd, 12.0f), -0.65f, 0.65f);
                            const float base_camber = is_tail_stab ? 0.0f : 0.22f;
                            const float cl = std::clamp(base_camber + 0.26f * pj_bias - aoa_term, -0.35f, 1.45f);
                            const float lift_mag = std::clamp(
                                air_frac * wing_area * 0.048f * v_fwd * cl * config_.aero_lift_scale,
                                -m * 110.0f,
                                m * 150.0f
                            );
                            const float damp_k = std::min(
                                0.032f * wing_area * air_frac * config_.aero_lift_scale,
                                0.20f * m / safe_dt
                            );
                            const Vec3 f_damp = -n_wing * std::clamp(damp_k * vn_air, -m * 140.0f, m * 140.0f);
                            const Vec3 lift_dir = (Vec3{0.0f, 0.0f, 0.45f} + q_root.up() * 0.55f).normalized({0.0f, 0.0f, 1.0f});
                            const Vec3 f_lift = lift_dir * lift_mag;
                            // Descending through air converts part of vertical airflow into forward glide speed
                            const float sink_spd = std::max(0.0f, -v_wing_rel.z);
                            const float glide_fwd = is_tail_stab ? 0.0f : std::min(
                                0.016f * wing_area * sink_spd * air_frac * config_.aero_lift_scale,
                                m * 35.0f
                            );
                            const Vec3 f_glide_conv = q_root.forward() * glide_fwd;
                            const Vec3 f_para_drag = -v_wing_rel * std::min(
                                0.0022f * wing_area * air_frac,
                                0.05f * m / safe_dt
                            );
                            const Vec3 f_aero_glide = f_lift + f_damp + f_glide_conv + f_para_drag;
                            f_tot += f_aero_glide;
                            add_aero_torque(f_aero_glide, 0.35f);
                        }

                        // 2. Active flapping CPG lift + thrust + rudder steering (dedicated Wing segments only)
                        if (is_true_wing && !eff_dormant && !is_spore && has_cpg && config_.aero_flap_scale > 0.0f) {
                            const float v_beat = std::abs(v_sweep.dot(n_wing));
                            if (!is_tail_stab) {
                                const float climb_mod = std::clamp(0.75f + 0.65f * pitch_jump_cmd, 0.10f, 1.50f);
                                const float flap_lift_mag = std::min(
                                    0.072f * air_frac * wing_area * v_beat * climb_mod * config_.aero_flap_scale,
                                    m * 150.0f
                                );
                                float seg_drive = drive_cmd;
                                if (seg_side > 0) {
                                    seg_drive = std::clamp(drive_cmd - 0.85f * turn_cmd, -1.0f, 1.0f);
                                } else if (seg_side < 0) {
                                    seg_drive = std::clamp(drive_cmd + 0.85f * turn_cmd, -1.0f, 1.0f);
                                }
                                const float flap_thrust_mag = std::clamp(
                                    0.032f * air_frac * wing_area * v_beat * seg_drive * config_.aero_flap_scale,
                                    -m * 60.0f,
                                    m * 85.0f
                                );
                                const Vec3 flap_up = (Vec3{0.0f, 0.0f, 0.65f} + q_root.up() * 0.35f).normalized({0.0f, 0.0f, 1.0f});
                                const Vec3 f_flap = flap_up * flap_lift_mag + q_root.forward() * flap_thrust_mag;
                                f_tot += f_flap;
                                add_aero_torque(f_flap, 0.45f);
                            } else if (std::abs(turn_cmd) > 1e-4f) {
                                // Centerline tail wing steering rudder in air
                                tau_world.z += turn_cmd * air_frac * wing_area * (0.65f + 0.05f * v_fwd);
                            }
                        }

                        // 3. Dedicated Wing energy burn (cheap while gliding, scales with flapping effort)
                        if (is_true_wing && !eff_dormant && !is_spore) {
                            const float effort = std::abs(drive_cmd) + 0.35f * std::max(0.0f, pitch_jump_cmd);
                            const float area_factor = std::min(2.5f, wing_area / 80.0f);
                            m_burn += effort * config_.wing_energy_cost * area_factor * air_frac;
                        }
                    }
                }

                // C. Muscle energy burn + non-CPG direct muscle thrust (peristaltic / zero-CPG morphologies).
                if (k >= 1U && !eff_dormant && !is_spore && seg.type == OrganType::Muscle) {
                    const float side_thresh = 0.5f;
                    const Vec3 lm = pose.local_mid();
                    float eff_drive = drive_cmd;
                    if (std::abs(lm.y) > side_thresh && std::abs(turn_cmd) > 1e-4f) {
                        const float side_bias = (lm.y > 0.0f) ? -0.6f : 0.6f;
                        eff_drive = std::clamp(drive_cmd + turn_cmd * side_bias, -1.0f, 1.0f);
                    }
                    m_burn += (std::abs(eff_drive) + 0.4f * std::abs(turn_cmd)) * config_.muscle_energy_cost;

                    if (!has_cpg) {
                        const Vec3 lf = pose.local_orient.forward().normalized({1.0f, 0.0f, 0.0f});
                        const Vec3 local_f = lf * (eff_drive * config_.muscle_thrust_force);
                        const Vec3 world_f = q_root.rotate_vec(local_f);
                        f_tot += world_f;
                        tau_world.z += (lm.x * local_f.y - lm.y * local_f.x) + turn_cmd * config_.muscle_steer_torque;
                    }
                }
            }

            if (sim_lod_on) {
                const Quat q_inv = q_root.conjugate();
                pool_.cached_prop_force_local[i] = q_inv.rotate_vec(f_tot - f_env);
                pool_.cached_prop_torque_local[i] = q_inv.rotate_vec(tau_world);
                pool_.cached_prop_burn[i] = m_burn;
            }

            // Ambient water/river current coupling (spores ride currents & aerial winds strongly; land creatures feel weak runoff).
            const float flow_env = is_spore ? 1.5f : (0.10f + 0.90f * water_blend);
            const float flow_couple = flow_drag * flow_env;
            f_tot.x += (flow.x - v_torso.x) * flow_couple * m;
            f_tot.y += (flow.y - v_torso.y) * flow_couple * m;
            if (is_spore && config_.enable_weather && water_blend < 0.5f) {
                const Vec2 sp_wind = fields_.sample_wind(px, py, pz);
                const float wind_couple = 0.65f * (1.0f - water_blend);
                f_tot.x += (sp_wind.x - v_torso.x) * wind_couple * m;
                f_tot.y += (sp_wind.y - v_torso.y) * wind_couple * m;
            }

            // Sticky silk web elastic tether force when webbed by BioLauncher (param=0).
            if (pool_.web_ticks[i] > 0U) {
                const float wdx = shortest_delta(px, pool_.web_anchor_x[i], config_.world_width, config_.topology);
                const float wdy = shortest_delta(py, pool_.web_anchor_y[i], config_.world_height, config_.topology);
                const float wdz = pool_.web_anchor_z[i] - pz;
                const float wdist = std::sqrt(wdx * wdx + wdy * wdy + wdz * wdz);
                constexpr float kWebSlack = 1.5f;
                if (wdist > kWebSlack) {
                    const float stretch = std::min(wdist - kWebSlack, 28.0f);
                    const float pull = (28.0f * stretch) * m / wdist;
                    f_tot.x += wdx * pull;
                    f_tot.y += wdy * pull;
                    f_tot.z += wdz * pull * 0.65f;
                }
            }

            // Upright pitch & roll stabilization torque (righting reflex + slope alignment + airborne banking).
            const Vec3 fwd_xy{cos_a, sin_a, 0.0f};
            const float land_pitch = std::clamp(
                std::atan2(-fwd_xy.dot(n_terr), std::max(0.20f, n_terr.z)),
                -0.75f, 0.75f
            );
            const float water_pitch = (eff_dormant || is_spore) ? 0.0f : (0.45f * pitch_jump_cmd);
            float target_pitch = land_pitch * (1.0f - water_blend) + water_pitch * water_blend;

            const Vec3 right_xy{sin_a, -cos_a, 0.0f};
            const float land_roll = std::clamp(
                std::atan2(right_xy.dot(n_terr), std::max(0.20f, n_terr.z)),
                -0.55f, 0.55f
            );
            const float water_roll = (eff_dormant || is_spore) ? 0.0f : (-0.25f * turn_cmd);
            float target_roll = land_roll * (1.0f - water_blend) + water_roll * water_blend;

            const float alt_above_surf = pz - std::max(terr_z, sea_z);
            const bool has_true_wings = (body_i.type_counts[static_cast<uint8_t>(OrganType::Wing)] > 0U);
            if (pool_.limb_contact_frac[i] < 0.01f && alt_above_surf > core_rz + 4.5f &&
                water_blend < 0.20f && (has_true_wings || body_i.total_wing_area > 2.0f)) {
                target_pitch = (eff_dormant || is_spore) ? 0.0f : std::clamp(0.32f * pitch_jump_cmd, -0.55f, 0.55f);
                target_roll = (eff_dormant || is_spore) ? 0.0f : std::clamp(-0.50f * turn_cmd, -0.65f, 0.65f);
            }

            const float ix_body = std::max(0.5f, body_i.inertia_diag.x);
            const float iy_body = std::max(0.5f, body_i.inertia_diag.y);
            const float right_pitch = (kp_ang * (target_pitch - pitch_i) - kd_ang * pool_.omega_pitch[i]) * iy_body;
            const float right_roll = (kp_ang * (target_roll - roll_i) - kd_ang * pool_.omega_roll[i]) * ix_body;

            pool_.force_x[i] = f_tot.x;
            pool_.force_y[i] = f_tot.y;
            pool_.force_z[i] = f_tot.z;
            pool_.torque_yaw[i] = tau_world.z;
            pool_.torque_pitch[i] = tau_world.dot(q_root.right()) + right_pitch;
            pool_.torque_roll[i] = tau_world.dot(q_root.forward()) + right_roll;
            pool_.muscle_energy_burn[i] = m_burn;
        }
    });
}

bool Simulation::try_dominance_spar(
    uint32_t a,
    uint32_t b,
    float nx_a_to_b,
    float ny_a_to_b,
    float nz_a_to_b,
    float closing_speed
) noexcept {
    if (!config_.enable_social || !config_.enable_ecology) {
        return false;
    }
    if (sparred_this_tick_[a] != 0U || sparred_this_tick_[b] != 0U) {
        return false;
    }
    const uint8_t fa = pool_.flags[a];
    const uint8_t fb = pool_.flags[b];
    constexpr uint8_t kBlocked = kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore;
    if ((fa & kBlocked) != 0U || (fb & kBlocked) != 0U) {
        return false;
    }
    if (pool_.social_role[a] == SocialRole::Juvenile || pool_.social_role[b] == SocialRole::Juvenile) {
        return false;
    }
    if (pool_.dominance_cooldown[a] != 0U || pool_.dominance_cooldown[b] != 0U) {
        return false;
    }
    // Keep manual-control physics unit tests isolated unless explicitly opting into dominance_act.
    const bool manual_a = (fa & kEntityFlagManualControl) != 0U;
    const bool manual_b = (fb & kEntityFlagManualControl) != 0U;
    if ((manual_a && pool_.actuators[a].dominance_act <= 0.40f) ||
        (manual_b && pool_.actuators[b].dominance_act <= 0.40f)) {
        return false;
    }
    const bool same_grp = (pool_.group_id[a] != 0U && pool_.group_id[a] == pool_.group_id[b]);
    const bool same_sp = (pool_.species_id[a] == pool_.species_id[b]);
    if (!same_grp && !same_sp) {
        return false;
    }
    if (pool_.family_id[a] != 0U && pool_.family_id[a] == pool_.family_id[b]) {
        return false;
    }
    if (pool_.hp[a] <= 0.50f * pool_.max_hp[a] || pool_.hp[b] <= 0.50f * pool_.max_hp[b]) {
        return false;
    }
    const bool willing_a = (pool_.traits[a].dominance_drive >= 0.35f) || (pool_.actuators[a].dominance_act > 0.40f);
    const bool willing_b = (pool_.traits[b].dominance_drive >= 0.35f) || (pool_.actuators[b].dominance_act > 0.40f);
    if (!willing_a || !willing_b) {
        return false;
    }
    const bool has_male = (pool_.sex[a] == BiologicalSex::Male || pool_.sex[b] == BiologicalSex::Male);
    const bool non_dimorphic = (pool_.traits[a].sexual_dimorphism < 0.25f && pool_.traits[b].sexual_dimorphism < 0.25f);
    if (!has_male && !non_dimorphic && !same_grp) {
        return false;
    }
    const bool leadership_stakes =
        (pool_.social_role[a] == SocialRole::Alpha || pool_.social_role[b] == SocialRole::Alpha) ||
        (pool_.traits[a].dominance_drive >= 0.45f && pool_.traits[b].dominance_drive >= 0.45f) ||
        (pool_.actuators[a].dominance_act > 0.40f && pool_.actuators[b].dominance_act > 0.40f);
    if (!leadership_stakes) {
        return false;
    }

    const float dom_a = compute_entity_dominance(a);
    const float dom_b = compute_entity_dominance(b);
    std::atomic_ref<float>(pool_.dominance_score[a]).store(dom_a, std::memory_order_relaxed);
    std::atomic_ref<float>(pool_.dominance_score[b]).store(dom_b, std::memory_order_relaxed);

    const float spk_a = static_cast<float>(pool_.body[a].type_counts[static_cast<uint8_t>(OrganType::Spike)]);
    const float spk_b = static_cast<float>(pool_.body[b].type_counts[static_cast<uint8_t>(OrganType::Spike)]);
    const float power_a = dom_a + closing_speed * 0.15f + 0.5f * spk_a;
    const float power_b = dom_b + closing_speed * 0.15f + 0.5f * spk_b;

    const uint32_t winner = (power_a > power_b || (power_a == power_b && pool_.id[a] < pool_.id[b])) ? a : b;
    const uint32_t loser = (winner == a) ? b : a;

    // Non-lethal ritualized spar damage (strictly keeps Core HP >= 35% of Core max HP).
    const float base_spar_dmg = config_.spike_base_damage * config_.dominance_spar_damage_scale;
    for (uint32_t ent : {a, b}) {
        const float core_max = (pool_.blueprint[ent].count == 1U)
            ? pool_.body[ent].total_max_hp
            : segment_max_hp(pool_.blueprint[ent].segments[0]);
        const float hp_floor = 0.35f * core_max;
        const float dmg = (ent == loser) ? base_spar_dmg : (0.5f * base_spar_dmg);
        if (pool_.body[ent].segment_hp[0] > hp_floor && dmg > 0.0f) {
            pool_.body[ent].segment_hp[0] = std::max(hp_floor, pool_.body[ent].segment_hp[0] - dmg);
            body_dirty_[ent] = 1U;
        }
    }

    // Ritualized knockback separation impulse.
    const float knock = 14.0f;
    pool_.vx[a] -= nx_a_to_b * knock;
    pool_.vy[a] -= ny_a_to_b * knock;
    pool_.vz[a] -= nz_a_to_b * knock * 0.25f;
    pool_.vx[b] += nx_a_to_b * knock;
    pool_.vy[b] += ny_a_to_b * knock;
    pool_.vz[b] += nz_a_to_b * knock * 0.25f;

    pool_.dominance_elo[winner] = std::min(12.0f, pool_.dominance_elo[winner] + 2.5f);
    ++pool_.dominance_wins[winner];
    pool_.dominance_cooldown[winner] = std::max(1U, config_.dominance_cooldown_ticks / 2U);

    pool_.dominance_elo[loser] = std::max(-4.0f, pool_.dominance_elo[loser] - 1.5f);
    pool_.dominance_cooldown[loser] = std::max(1U, config_.dominance_cooldown_ticks);

    std::atomic_ref<float>(pool_.dominance_score[winner]).store(compute_entity_dominance(winner), std::memory_order_relaxed);
    std::atomic_ref<float>(pool_.dominance_score[loser]).store(compute_entity_dominance(loser), std::memory_order_relaxed);

    // Immediate Alpha crown transfer if the reigning group Alpha was defeated.
    if (same_grp && pool_.social_role[loser] == SocialRole::Alpha) {
        pool_.social_role[winner] = SocialRole::Alpha;
        pool_.social_role[loser] = (pool_.traits[loser].diet >= 0.55f && pool_.traits[loser].pack_coordination >= 0.35f)
            ? SocialRole::Hunter
            : SocialRole::Follower;
        const EntityHandle win_h = pool_.handle_at(winner);
        pool_.group_alpha[winner] = win_h;
        pool_.group_alpha[loser] = win_h;
    }

    pool_.social_activity_flags[a] = static_cast<uint8_t>(pool_.social_activity_flags[a] | kSocialActivitySparring);
    pool_.social_activity_flags[b] = static_cast<uint8_t>(pool_.social_activity_flags[b] | kSocialActivitySparring);
    pool_.spar_partner[a] = pool_.handle_at(b);
    pool_.spar_partner[b] = pool_.handle_at(a);
    sparred_this_tick_[a] = 1U;
    sparred_this_tick_[b] = 1U;
    std::atomic_ref<uint64_t>(total_dominance_contests_).fetch_add(1ULL, std::memory_order_relaxed);
    return true;
}

void Simulation::apply_cell_combat(
    uint32_t attacker,
    uint8_t att_cell,
    uint32_t defender,
    uint8_t def_cell,
    float nx_att_to_def,
    float ny_att_to_def,
    float nz_att_to_def,
    float closing_speed,
    float dt
) noexcept {
    if (!config_.enable_ecology) {
        return;
    }
    const uint8_t att_flags = pool_.flags[attacker];
    const uint8_t def_flags = pool_.flags[defender];
    if ((att_flags & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) != 0U) {
        return;
    }
    if ((def_flags & kEntityFlagPendingDeath) != 0U) {
        return;
    }
    // Brief grace period so newborn spores don't immediately get damaged by their parent on launch.
    if (((def_flags & kEntityFlagSpore) != 0U && pool_.parent_id[defender] == pool_.id[attacker] &&
         pool_.age_ticks[defender] < 30U)) {
        return;
    }

    // Kin & groupmate friendly-fire protection.
    if (config_.enable_social) {
        if (pool_.family_id[attacker] != 0U && pool_.family_id[attacker] == pool_.family_id[defender]) {
            return;
        }
        if (pool_.resolve_dense(pool_.family_parent[attacker]) == defender ||
            pool_.resolve_dense(pool_.family_parent[defender]) == attacker) {
            return;
        }
        if (pool_.group_id[attacker] != 0U && pool_.group_id[attacker] == pool_.group_id[defender] &&
            pool_.traits[attacker].sociability >= 0.28f) {
            return;
        }
    }

    const SegmentGene& att_gene = pool_.blueprint[attacker].segments[att_cell];
    const SegmentGene& def_gene = pool_.blueprint[defender].segments[def_cell];
    const OrganSpec& def_spec = organ_spec(def_gene.type);
    const float dmg_mult = 1.0f - def_spec.damage_reduction;
    const ActuatorState& att_act = pool_.actuators[attacker];
    const PhysiologyTraits& att_tr = pool_.traits[attacker];
    const PhysiologyTraits& def_tr = pool_.traits[defender];
    const float strike_boost = (att_gene.gp_channel == 2U)
        ? (1.0f + 0.35f * clamp_finite(att_act.limb_action, 0.0f, 1.0f))
        : 1.0f;

    // Pack hunting flanking synergy bonus for Spike & Mouth melee attacks.
    float pack_dmg_mult = 1.0f;
    if (config_.enable_social && (att_gene.type == OrganType::Spike || att_gene.type == OrganType::Mouth) &&
        pool_.group_id[attacker] != 0U && att_tr.pack_coordination >= 0.30f &&
        (def_flags & kEntityFlagSpore) == 0U) {
        const uint32_t att_gid = pool_.group_id[attacker];
        const float def_x = pool_.x[defender];
        const float def_y = pool_.y[defender];
        const float flank_r = 2.8f * (pool_.radius[defender] + pool_.radius[attacker]);
        uint32_t extra_packmates = 0U;
        bool has_rear_flank = false;
        const float att_dir_len = std::hypot(nx_att_to_def, ny_att_to_def);
        const float att_dx_n = (att_dir_len > 1e-5f) ? (nx_att_to_def / att_dir_len) : 1.0f;
        const float att_dy_n = (att_dir_len > 1e-5f) ? (ny_att_to_def / att_dir_len) : 0.0f;

        spatial_hash_.query_circle(
            def_x, def_y, flank_r, pool_.x.data(), pool_.y.data(), pool_.radius.data(), true,
            [&](uint32_t m, float dx, float dy, float dist_sq) {
                if (m == attacker || m == defender) {
                    return;
                }
                if (pool_.group_id[m] != att_gid || pool_.traits[m].pack_coordination < 0.30f) {
                    return;
                }
                if ((pool_.flags[m] & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) != 0U) {
                    return;
                }
                const float lim = 2.8f * (pool_.radius[defender] + pool_.radius[m]);
                if (dist_sq > lim * lim) {
                    return;
                }
                ++extra_packmates;
                const float d = std::sqrt(dist_sq);
                if (d > 1e-4f) {
                    // Vector from mate m -> defender is (-dx/d, -dy/d) since query dx = x[m] - def_x.
                    const float mdx = -dx / d;
                    const float mdy = -dy / d;
                    if (mdx * att_dx_n + mdy * att_dy_n < -0.15f) {
                        has_rear_flank = true;
                    }
                }
            }
        );

        if (extra_packmates > 0U) {
            const float raw_bonus =
                static_cast<float>(extra_packmates) * config_.pack_flank_damage_bonus +
                (has_rear_flank ? 0.10f : 0.0f);
            pack_dmg_mult = 1.0f + std::min(config_.pack_flank_damage_cap, raw_bonus);
            pack_hit_this_tick_[defender] = 1U;
        }
    }

    auto on_melee_hit_social = [&]() noexcept {
        // Emit sharp acoustic combat impact vibration regardless of social toggle.
        AcousticEvent impact{};
        impact.x = pool_.x[defender];
        impact.y = pool_.y[defender];
        impact.z = pool_.z[defender];
        impact.intensity = 0.72f;
        impact.radius = config_.sensor_radius * 1.15f;
        impact.pitch = 0.45f;
        impact.source_id = pool_.id[attacker];
        impact.species_id = pool_.species_id[attacker];
        impact.group_id = pool_.group_id[attacker];
        impact.family_id = pool_.family_id[attacker];
        impact.kind = SoundKind::Movement;
        impact.is_underwater = (pool_.z[defender] < fields_.effective_sea_level_z()) ? 1U : 0U;
        (void)acoustics_.emit(impact);

        if (!config_.enable_social) {
            return;
        }
        pool_.alarm_level[defender] = 1.0f;
        if (att_tr.diet >= 0.50f && att_tr.pack_coordination >= 0.30f && (def_flags & kEntityFlagSpore) == 0U) {
            pool_.pack_target[attacker] = pool_.handle_at(defender);
            pool_.pack_target_timer[attacker] = 180U;
        }
        // Parental defense: if a bonded juvenile is attacked, alert its parent and target the attacker.
        if (pool_.social_role[defender] == SocialRole::Juvenile) {
            const uint32_t p = pool_.resolve_dense(pool_.family_parent[defender]);
            if (p != EntityHandle::kInvalidSlot && p != attacker && p != defender &&
                (pool_.flags[p] & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) == 0U) {
                pool_.alarm_level[p] = 1.0f;
                pool_.pack_target[p] = pool_.handle_at(attacker);
                pool_.pack_target_timer[p] = 120U;
            }
        }
    };

    if (att_gene.type == OrganType::Spike) {
        const Quat q_att = Quat::from_euler_yxz(pool_.yaw[attacker], pool_.pitch[attacker], pool_.roll[attacker]);
        const Vec3 world_dir = (q_att * pool_.body[attacker].poses[att_cell].local_orient).forward().normalized({1.0f, 0.0f, 0.0f});
        const float align = std::clamp(
            world_dir.x * nx_att_to_def + world_dir.y * ny_att_to_def + world_dir.z * nz_att_to_def,
            0.2f, 1.0f
        );

        const float mass_scale = std::sqrt(std::max(0.25f, pool_.mass[attacker]));
        const float raw_dmg = (config_.spike_base_damage + closing_speed * config_.spike_velocity_damage) *
                              mass_scale * align * strike_boost * pack_dmg_mult * std::min(1.0f, dt * 12.0f + 0.25f);
        const float final_dmg = raw_dmg * dmg_mult;
        if (final_dmg > 0.0f) {
            pool_.body[defender].segment_hp[def_cell] =
                std::max(0.0f, pool_.body[defender].segment_hp[def_cell] - final_dmg);
            if (def_cell == 0U && pool_.body[defender].segment_hp[0] <= 0.0f) {
                pool_.flags[defender] = static_cast<uint8_t>(pool_.flags[defender] | kEntityFlagPendingDeath);
            }
            body_dirty_[defender] = 1U;
            on_melee_hit_social();
        }
    } else if (att_gene.type == OrganType::Mouth) {
        const float ingest = clamp_finite(att_act.ingest, 0.0f, 1.0f);
        if (ingest > 0.05f) {
            const float carn_eff = 0.20f + 0.80f * att_tr.diet;
            const float raw_bite = config_.mouth_bite_rate * ingest * carn_eff * strike_boost * pack_dmg_mult * dt;
            const float final_bite = raw_bite * dmg_mult;
            const float before_hp = pool_.body[defender].segment_hp[def_cell];
            const float dealt = std::min(before_hp, final_bite);
            if (dealt > 0.0f) {
                pool_.body[defender].segment_hp[def_cell] = before_hp - dealt;
                if (def_cell == 0U && pool_.body[defender].segment_hp[0] <= 0.0f) {
                    pool_.flags[defender] = static_cast<uint8_t>(pool_.flags[defender] | kEntityFlagPendingDeath);
                }
                body_dirty_[defender] = 1U;
                pool_.energy[attacker] = std::min(
                    pool_.max_energy[attacker],
                    pool_.energy[attacker] + dealt * config_.mouth_bite_energy_gain * carn_eff
                );
                on_melee_hit_social();
            }
            // Defensive poison: biting a Venom segment poisons the attacker!
            if (def_gene.type == OrganType::Venom) {
                const float resist = att_tr.toxin_resistance;
                const float dose = config_.venom_base_dose * 0.75f * (1.0f - resist) * std::min(1.0f, dt * 8.0f + 0.15f);
                pool_.toxin_load[attacker] = std::min(100.0f, pool_.toxin_load[attacker] + dose);
            }
        }
    } else if (att_gene.type == OrganType::Venom) {
        const float boost = clamp_finite(att_act.venom, 0.0f, 1.0f);
        const float resist = def_tr.toxin_resistance;
        const float dose = config_.venom_base_dose * (0.45f + 0.55f * boost) *
                           (1.0f - resist) * std::min(1.0f, dt * 8.0f + 0.15f);
        if (dose > 0.0f) {
            pool_.toxin_load[defender] = std::min(100.0f, pool_.toxin_load[defender] + dose);
            if (boost > 0.0f) {
                pool_.energy[attacker] = std::max(0.0f, pool_.energy[attacker] - 0.08f * boost * dt);
            }
        }
    } else if (att_gene.type == OrganType::Grip) {
        const float latch_cmd = clamp_finite(att_act.latch, 0.0f, 1.0f);
        if (latch_cmd > 0.5f && pool_.latch_type[attacker] == LatchType::None &&
            (def_flags & kEntityFlagSpore) == 0U) {
            pool_.latch_type[attacker] = LatchType::Host;
            pool_.latch_target[attacker] = pool_.handle_at(defender);
            pool_.latch_local_cell[attacker] = att_cell;
            pool_.latch_host_cell[attacker] = def_cell;
        }
    }
}

void Simulation::phase2_ordered_commit() {
    acoustics_.clear();
    pending_effect_triggers_.clear();
    pending_births_.clear();
    const uint32_t count = pool_.count();
    if (count == 0U) {
        const float sea_z0 = fields_.effective_sea_level_z();
        commit_world_effects_and_triggers(config_.dt, sea_z0);
        if (config_.enable_world_objects) {
            commit_world_objects_and_carrying(config_.dt, sea_z0, 0U);
            for (PendingBirth& pb : pending_births_) {
                commit_pending_birth(pb);
            }
            world_objects_.rebuild_spatial_grid(config_);
        }
        acoustics_.rebuild_spatial_grid(config_);
        if (config_.enable_micro_fauna) {
            micro_pool_.phase2_commit(fields_, config_, tick_);
            micro_pool_.rebuild_spatial_grid(config_);
        }
        return;
    }

    const float dt = config_.dt;
    const float world_w = config_.world_width;
    const float world_h = config_.world_height;
    const Topology topo = config_.topology;
    const float max_speed = config_.max_speed;
    const float max_speed_sq = max_speed * max_speed;
    const float max_omega = config_.max_omega;
    const float ang_drag_factor = std::exp(-std::max(0.0f, config_.angular_drag) * dt);
    const bool bounded = (topo == Topology::Bounded);
    const float sea_z = fields_.effective_sea_level_z();

    std::fill(body_dirty_.begin(), body_dirty_.begin() + count, 0U);
    std::fill(mated_this_tick_.begin(), mated_this_tick_.begin() + count, 0U);
    std::fill(sparred_this_tick_.begin(), sparred_this_tick_.begin() + count, 0U);
    std::fill(pack_hit_this_tick_.begin(), pack_hit_this_tick_.begin() + count, 0U);
    std::fill(sep_dx_.begin(), sep_dx_.begin() + count, 0.0f);
    std::fill(sep_dy_.begin(), sep_dy_.begin() + count, 0.0f);
    std::fill(sep_dz_.begin(), sep_dz_.begin() + count, 0.0f);
    pending_births_.clear();

    // Commit dormancy flag from Phase 1 actuators up-front so Steps 2A, 2C, and 2D
    // all observe a single consistent dormancy state (regardless of enable_ecology).
    for (uint32_t i = 0; i < count; ++i) {
        pool_.touched_rock[i] = 0U;
        pool_.touched_entity[i] = 0U;
        pool_.social_activity_flags[i] = 0U;
        pool_.spar_partner[i] = kInvalidHandle;
        if ((pool_.flags[i] & kEntityFlagSpore) == 0U) {
            if (pool_.actuators[i].want_dormant) {
                pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] | kEntityFlagDormant);
            } else {
                pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] & ~kEntityFlagDormant);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 2A: Pairwise 3D rigid-body segment collision impulses & combat.
    // ------------------------------------------------------------------------
    const float restitution = config_.restitution;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t c_cnt = contact_counts_[i];
        if (c_cnt == 0U) {
            continue;
        }
        const CellContact* slots = contacts_.data() + static_cast<size_t>(i) * kMaxContactsPerEntity;
        uint32_t k = 0U;
        while (k < c_cnt) {
            const uint32_t j = slots[k].other_dense;
            uint32_t group_end = k + 1U;
            while (group_end < c_cnt && slots[group_end].other_dense == j) {
                ++group_end;
            }

            if (j < count) {
                const bool latched_pair =
                    (pool_.latch_type[i] == LatchType::Host && pool_.resolve_dense(pool_.latch_target[i]) == j) ||
                    (pool_.latch_type[j] == LatchType::Host && pool_.resolve_dense(pool_.latch_target[j]) == i);

                // Check for sexual mating between compatible touching organisms before combat!
                bool mated_pair = false;
                if (config_.enable_ecology && config_.enable_reproduction &&
                    mated_this_tick_[i] == 0U && mated_this_tick_[j] == 0U &&
                    (pool_.flags[i] & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) == 0U &&
                    (pool_.flags[j] & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) == 0U &&
                    pool_.body[i].segment_hp[0] > 0.0f && pool_.body[j].segment_hp[0] > 0.0f &&
                    pool_.actuators[i].want_reproduce_sexual && pool_.actuators[j].want_reproduce_sexual &&
                    pool_.repro_cooldown[i] == 0U && pool_.repro_cooldown[j] == 0U &&
                    pool_.age_ticks[i] >= config_.repro_min_age_ticks &&
                    pool_.age_ticks[j] >= config_.repro_min_age_ticks &&
                    (!config_.enable_social || are_sexes_compatible(pool_.sex[i], pool_.sex[j])) &&
                    (pool_.count() + pending_births_.size()) < pool_.capacity()) {
                    const float sex_scale = config_.sexual_energy_cost_scale;
                    // mating_preference [0..1] smoothly biases sexual energy readiness around neutral 0.50.
                    float sex_bias_i = 1.0f - 0.20f * (pool_.traits[i].mating_preference - 0.5f);
                    float sex_bias_j = 1.0f - 0.20f * (pool_.traits[j].mating_preference - 0.5f);
                    bool alpha_mating_ok = true;
                    if (config_.enable_social &&
                        ((pool_.sex[i] == BiologicalSex::Female && pool_.sex[j] == BiologicalSex::Male) ||
                         (pool_.sex[j] == BiologicalSex::Female && pool_.sex[i] == BiologicalSex::Male))) {
                        const uint32_t fem = (pool_.sex[i] == BiologicalSex::Female) ? i : j;
                        const uint32_t mal = (fem == i) ? j : i;
                        float& mal_bias = (mal == i) ? sex_bias_i : sex_bias_j;
                        if (pool_.group_id[fem] != 0U) {
                            const uint32_t alpha_idx = pool_.resolve_dense(pool_.group_alpha[fem]);
                            if (alpha_idx != EntityHandle::kInvalidSlot && alpha_idx < count &&
                                pool_.sex[alpha_idx] == BiologicalSex::Male) {
                                if (mal == alpha_idx) {
                                    mal_bias *= 0.88f;
                                } else {
                                    const Vec2 dfa = shortest_delta_vec(
                                        {pool_.x[fem], pool_.y[fem]},
                                        {pool_.x[alpha_idx], pool_.y[alpha_idx]},
                                        world_w, world_h, topo
                                    );
                                    const float dist_fa = std::hypot(dfa.x, dfa.y);
                                    if (dist_fa <= config_.social_radius) {
                                        const bool challenger_ok =
                                            (pool_.dominance_score[mal] >= 0.70f * pool_.dominance_score[alpha_idx]) ||
                                            (dist_fa > 0.65f * config_.social_radius);
                                        if (!challenger_ok) {
                                            alpha_mating_ok = false;
                                        } else {
                                            mal_bias *= 1.45f;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    const float req_i = std::max(
                        config_.repro_min_energy * sex_scale * sex_bias_i,
                        pool_.max_energy[i] * pool_.traits[i].repro_energy_ratio * sex_scale * sex_bias_i
                    );
                    const float req_j = std::max(
                        config_.repro_min_energy * sex_scale * sex_bias_j,
                        pool_.max_energy[j] * pool_.traits[j].repro_energy_ratio * sex_scale * sex_bias_j
                    );
                    if (alpha_mating_ok && pool_.energy[i] >= req_i && pool_.energy[j] >= req_j) {
                        bool has_active_contact = false;
                        for (uint32_t m = k; m < group_end; ++m) {
                            if (pool_.body[i].is_segment_grown(slots[m].cell_a) &&
                                pool_.body[j].is_segment_grown(slots[m].cell_b) &&
                                pool_.body[i].segment_hp[slots[m].cell_a] > 0.0f &&
                                pool_.body[j].segment_hp[slots[m].cell_b] > 0.0f) {
                                has_active_contact = true;
                                break;
                            }
                        }
                        if (has_active_contact) {
                            const Genome ga = extract_genome(i);
                            const Genome gb = extract_genome(j);
                            bool is_courtship_mating = false;
                            if (compute_genome_distance(ga, gb) <= config_.mating_distance_threshold &&
                                evaluate_mate_choice(i, j, is_courtship_mating)) {
                                const Vec2 delta_ij = shortest_delta_vec(
                                    {pool_.x[i], pool_.y[i]}, {pool_.x[j], pool_.y[j]}, world_w, world_h, topo
                                );
                                const float mid_x = pool_.x[i] + 0.5f * delta_ij.x;
                                const float mid_y = pool_.y[i] + 0.5f * delta_ij.y;
                                const float cell_r = 0.5f * (segment_bounding_radius(pool_.blueprint[i].segments[0]) +
                                                             segment_bounding_radius(pool_.blueprint[j].segments[0]));
                                const float off_d = cell_r * 2.4f;
                                const std::array<Vec2, 5> cand_offs = {{
                                    {0.0f, 0.0f},
                                    {off_d, 0.0f},
                                    {-off_d, 0.0f},
                                    {0.0f, off_d},
                                    {0.0f, -off_d},
                                }};
                                float sx = 0.0f;
                                float sy = 0.0f;
                                bool valid_spot = false;
                                for (const Vec2& co : cand_offs) {
                                    const float rx = mid_x + co.x;
                                    const float ry = mid_y + co.y;
                                    if (bounded && (rx < cell_r || rx > world_w - cell_r ||
                                                    ry < cell_r || ry > world_h - cell_r)) {
                                        continue;
                                    }
                                    const float wx = apply_topology_coord(rx, world_w, topo);
                                    const float wy = apply_topology_coord(ry, world_h, topo);
                                    if (!fields_.is_rock_at(wx, wy)) {
                                        sx = wx;
                                        sy = wy;
                                        valid_spot = true;
                                        break;
                                    }
                                }

                                if (valid_spot) {
                                    const float zygote_bio = cell_spec(CellType::Core).biomass_cost;
                                    const float sur_i = std::max(0.0f, pool_.biomass[i] - pool_.body[i].living_biomass);
                                    const float sur_j = std::max(0.0f, pool_.biomass[j] - pool_.body[j].living_biomass);
                                    const float parent_sur = sur_i + sur_j;
                                    const float deficit = std::max(0.0f, zygote_bio - parent_sur);
                                    if (deficit <= 1e-6f || fields_.nutrient_at(sx, sy) >= deficit) {
                                        float from_grid = 0.0f;
                                        if (deficit > 1e-6f) {
                                            from_grid = fields_.consume_nutrient(sx, sy, deficit);
                                        }
                                        float rem_bio = std::max(0.0f, zygote_bio - from_grid);
                                        const float take_i = std::min(pool_.biomass[i], std::min(sur_i, 0.5f * rem_bio));
                                        rem_bio -= take_i;
                                        const float take_j = std::min(pool_.biomass[j], std::min(sur_j, rem_bio));
                                        rem_bio -= take_j;
                                        const float extra_i = std::min(std::max(0.0f, sur_i - take_i), rem_bio);
                                        rem_bio -= extra_i;
                                        const float total_take_i = take_i + extra_i;
                                        const float total_take_j = take_j;
                                        const float child_bio = from_grid + total_take_i + total_take_j;

                                        if (child_bio > 1e-6f) {
                                            pool_.biomass[i] -= total_take_i;
                                            pool_.biomass[j] -= total_take_j;

                                            const float share_i = std::min(
                                                pool_.energy[i] * pool_.traits[i].offspring_energy_share * sex_scale,
                                                std::max(0.0f, pool_.energy[i] - 0.5f)
                                            );
                                            const float share_j = std::min(
                                                pool_.energy[j] * pool_.traits[j].offspring_energy_share * sex_scale,
                                                std::max(0.0f, pool_.energy[j] - 0.5f)
                                            );
                                            pool_.energy[i] -= share_i;
                                            pool_.energy[j] -= share_j;
                                            pool_.repro_cooldown[i] = config_.repro_cooldown_ticks;
                                            pool_.repro_cooldown[j] = config_.repro_cooldown_ticks;
                                            mated_this_tick_[i] = 1U;
                                            mated_this_tick_[j] = 1U;
                                            mated_pair = true;

                                            Rng mate_rng(derive_seed(
                                                config_.seed, tick_,
                                                pool_.id[i] ^ (pool_.id[j] * 0x9E3779B97F4A7C15ULL)
                                            ));
                                            Genome child_g = crossover_genomes_raw(ga, gb, mate_rng);
                                            const uint32_t mut_cnt = mutate_genome(
                                                child_g, mate_rng, config_.mutation_rate_scale
                                            );
                                            const bool primary_is_i = mate_rng.chance(0.5f);
                                            const uint32_t primary_sid = primary_is_i
                                                ? pool_.species_id[i]
                                                : pool_.species_id[j];

                                            PendingBirth pb{};
                                            pb.kind = BirthKind::Sexual;
                                            pb.parent_species_id = primary_sid;
                                            pb.mutation_events = mut_cnt;
                                            pb.desc.x = sx;
                                            pb.desc.y = sy;
                                            pb.desc.z = 0.5f * (pool_.z[i] + pool_.z[j]);
                                            pb.desc.yaw = mate_rng.uniform_f32(-kPi, kPi);
                                            pb.desc.vx = 0.5f * (pool_.vx[i] + pool_.vx[j]);
                                            pb.desc.vy = 0.5f * (pool_.vy[i] + pool_.vy[j]);
                                            pb.desc.vz = 0.5f * (pool_.vz[i] + pool_.vz[j]);
                                            pb.desc.omega_yaw = 0.0f;
                                            pb.desc.species_id = primary_sid;
                                            pb.desc.flags = kEntityFlagAlive;
                                            pb.desc.use_blueprint = true;
                                            pb.desc.blueprint = child_g.blueprint;
                                            pb.desc.use_brain = true;
                                            pb.desc.brain = child_g.brain;
                                            pb.desc.generation = std::max(pool_.generation[i], pool_.generation[j]) + 1U;
                                            pb.desc.initial_grown_segments = 1U;
                                            pb.desc.drag_scale = config_.linear_drag;
                                            pb.desc.traits = child_g.traits;
                                            pb.desc.use_traits_color = true;
                                            pb.desc.parent_id = primary_is_i ? pool_.id[i] : pool_.id[j];
                                            pb.desc.sex = (child_g.traits.sexual_dimorphism < 0.25f)
                                                ? BiologicalSex::Hermaphrodite
                                                : (mate_rng.chance(0.5f) ? BiologicalSex::Male : BiologicalSex::Female);
                                            if (config_.enable_social) {
                                                uint32_t care_p = EntityHandle::kInvalidSlot;
                                                if (pool_.sex[i] == BiologicalSex::Female && pool_.traits[i].parental_care >= 0.25f) {
                                                    care_p = i;
                                                } else if (pool_.sex[j] == BiologicalSex::Female && pool_.traits[j].parental_care >= 0.25f) {
                                                    care_p = j;
                                                } else {
                                                    const uint32_t p1 = primary_is_i ? i : j;
                                                    const uint32_t p2 = primary_is_i ? j : i;
                                                    if (pool_.traits[p1].parental_care >= 0.25f) {
                                                        care_p = p1;
                                                    } else if (pool_.traits[p2].parental_care >= 0.25f) {
                                                        care_p = p2;
                                                    }
                                                }
                                                if (care_p != EntityHandle::kInvalidSlot) {
                                                    if (pool_.family_id[care_p] == 0U) {
                                                        pool_.family_id[care_p] = static_cast<uint32_t>(pool_.id[care_p]);
                                                    }
                                                    pb.desc.family_id = pool_.family_id[care_p];
                                                    pb.desc.family_parent = pool_.handle_at(care_p);
                                                    pb.desc.group_id = pool_.group_id[care_p];
                                                    pb.desc.social_role = SocialRole::Juvenile;
                                                }
                                            }
                                            const bool parent_auto =
                                                (pool_.body[i].type_counts[static_cast<uint8_t>(OrganType::Photosynthesizer)] > 0U) ||
                                                (pool_.body[j].type_counts[static_cast<uint8_t>(OrganType::Photosynthesizer)] > 0U);
                                            const float fix_cost = parent_auto ? 0.0f : (from_grid * 6.0f);
                                            pb.desc.energy = std::max(2.0f, (share_i + share_j) * 0.78f - fix_cost);
                                            pb.desc.biomass = child_bio;
                                            pb.lay_as_egg = config_.enable_world_objects &&
                                                (0.5f * (pool_.traits[i].oviparity + pool_.traits[j].oviparity) >= 0.50f);
                                            pb.is_courtship_mating = is_courtship_mating;
                                            pending_births_.push_back(pb);
                                        } else if (from_grid > 0.0f) {
                                            (void)fields_.deposit_detritus(sx, sy, from_grid);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                float best_pen = 0.0f;
                float best_nx = 0.0f;
                float best_ny = 0.0f;
                float best_nz = 0.0f;
                bool sparred_pair = false;
                bool groomed_pair = false;

                if (!mated_pair && !latched_pair && config_.enable_ecology) {
                    bool has_live_seg = false;
                    for (uint32_t m = k; m < group_end; ++m) {
                        if (pool_.body[i].is_cell_grown(slots[m].cell_a) &&
                            pool_.body[j].is_cell_grown(slots[m].cell_b) &&
                            pool_.body[i].segment_hp[slots[m].cell_a] > 0.0f &&
                            pool_.body[j].segment_hp[slots[m].cell_b] > 0.0f) {
                            has_live_seg = true;
                            break;
                        }
                    }
                    if (has_live_seg && (try_symbiotic_cleaning(i, j, dt) || try_symbiotic_cleaning(j, i, dt))) {
                        groomed_pair = true;
                        ++total_symbiotic_cleanings_;
                    }
                }

                const Quat q_ci = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
                const Quat q_cj = Quat::from_euler_yxz(pool_.yaw[j], pool_.pitch[j], pool_.roll[j]);
                const Vec3 wi_right = q_ci.right();
                const Vec3 wi_fwd = q_ci.forward();
                const Vec3 wj_right = q_cj.right();
                const Vec3 wj_fwd = q_cj.forward();

                if (!mated_pair && !groomed_pair && !latched_pair && config_.enable_social) {
                    float max_cs = 0.0f;
                    float spar_nx = slots[k].nx;
                    float spar_ny = slots[k].ny;
                    float spar_nz = slots[k].nz;
                    bool has_valid_c = false;
                    for (uint32_t m = k; m < group_end; ++m) {
                        const CellContact& c = slots[m];
                        if (!pool_.body[i].is_cell_grown(c.cell_a) || !pool_.body[j].is_cell_grown(c.cell_b)) {
                            continue;
                        }
                        has_valid_c = true;
                        const Vec3 n3{c.nx, c.ny, c.nz};
                        const float rv_n = (Vec3{pool_.vx[j] - pool_.vx[i], pool_.vy[j] - pool_.vy[i], pool_.vz[j] - pool_.vz[i]}).dot(n3);
                        const float cs = std::max(0.0f, -rv_n);
                        if (cs >= max_cs) {
                            max_cs = cs;
                            spar_nx = c.nx;
                            spar_ny = c.ny;
                            spar_nz = c.nz;
                        }
                    }
                    if (has_valid_c) {
                        sparred_pair = try_dominance_spar(i, j, spar_nx, spar_ny, spar_nz, max_cs);
                    }
                }

                for (uint32_t m = k; m < group_end; ++m) {
                    const CellContact& c = slots[m];
                    if (!pool_.body[i].is_cell_grown(c.cell_a) || !pool_.body[j].is_cell_grown(c.cell_b)) {
                        continue;
                    }

                    pool_.touched_entity[i] = 1U;
                    pool_.touched_entity[j] = 1U;

                    // 3D contact point velocities: v_p = v + omega x r.
                    const Vec3 n3{c.nx, c.ny, c.nz};
                    const Vec3 ra3{c.rel_ax, c.rel_ay, c.rel_az};
                    const Vec3 rb3{c.rel_bx, c.rel_by, c.rel_bz};
                    const Vec3 wi_vec = Vec3{0.0f, 0.0f, 1.0f} * pool_.omega_yaw[i] +
                                        wi_right * pool_.omega_pitch[i] + wi_fwd * pool_.omega_roll[i];
                    const Vec3 wj_vec = Vec3{0.0f, 0.0f, 1.0f} * pool_.omega_yaw[j] +
                                        wj_right * pool_.omega_pitch[j] + wj_fwd * pool_.omega_roll[j];
                    const Vec3 va = Vec3{pool_.vx[i], pool_.vy[i], pool_.vz[i]} + wi_vec.cross(ra3);
                    const Vec3 vb = Vec3{pool_.vx[j], pool_.vy[j], pool_.vz[j]} + wj_vec.cross(rb3);

                    const float rv_n = (vb - va).dot(n3);
                    const float closing_speed = std::max(0.0f, -rv_n);

                    if (!latched_pair) {
                        const float inv_mi = pool_.inv_mass[i];
                        const float inv_mj = pool_.inv_mass[j];
                        const Vec3 inv_i3a = pool_.inv_inertia_3d[i];
                        const Vec3 inv_i3b = pool_.inv_inertia_3d[j];

                        if (rv_n < 0.0f) {
                            const Vec3 rn_a = ra3.cross(n3);
                            const Vec3 rn_b = rb3.cross(n3);
                            const float rn_ay = rn_a.z;
                            const float rn_ap = rn_a.dot(wi_right);
                            const float rn_ar = rn_a.dot(wi_fwd);
                            const float rn_by = rn_b.z;
                            const float rn_bp = rn_b.dot(wj_right);
                            const float rn_br = rn_b.dot(wj_fwd);

                            const float denom = inv_mi + inv_mj +
                                rn_ay * rn_ay * inv_i3a.z + rn_ap * rn_ap * inv_i3a.y + rn_ar * rn_ar * inv_i3a.x +
                                rn_by * rn_by * inv_i3b.z + rn_bp * rn_bp * inv_i3b.y + rn_br * rn_br * inv_i3b.x;
                            if (denom > 1e-6f) {
                                const float j_imp = -(1.0f + restitution) * rv_n / denom;
                                const Vec3 imp = n3 * j_imp;

                                pool_.vx[i] -= imp.x * inv_mi;
                                pool_.vy[i] -= imp.y * inv_mi;
                                pool_.vz[i] -= imp.z * inv_mi;
                                pool_.omega_yaw[i] -= rn_ay * j_imp * inv_i3a.z;
                                pool_.omega_pitch[i] -= rn_ap * j_imp * inv_i3a.y;
                                pool_.omega_roll[i] -= rn_ar * j_imp * inv_i3a.x;

                                pool_.vx[j] += imp.x * inv_mj;
                                pool_.vy[j] += imp.y * inv_mj;
                                pool_.vz[j] += imp.z * inv_mj;
                                pool_.omega_yaw[j] += rn_by * j_imp * inv_i3b.z;
                                pool_.omega_pitch[j] += rn_bp * j_imp * inv_i3b.y;
                                pool_.omega_roll[j] += rn_br * j_imp * inv_i3b.x;
                            }
                        }

                        if (c.penetration > best_pen) {
                            best_pen = c.penetration;
                            best_nx = c.nx;
                            best_ny = c.ny;
                            best_nz = c.nz;
                        }
                    }

                    // Symmetric per-segment 3D combat & interaction resolution (skipped while mating, sparring, or symbiotic grooming).
                    if (!mated_pair && !sparred_pair && !groomed_pair) {
                        apply_cell_combat(i, c.cell_a, j, c.cell_b, c.nx, c.ny, c.nz, closing_speed, dt);
                        apply_cell_combat(j, c.cell_b, i, c.cell_a, -c.nx, -c.ny, -c.nz, closing_speed, dt);
                    }
                }

                // Accumulate at most ONE positional correction per (i, j) pair using deepest penetration.
                if (!latched_pair && best_pen > 0.05f) {
                    const float inv_mi = pool_.inv_mass[i];
                    const float inv_mj = pool_.inv_mass[j];
                    const float inv_sum = inv_mi + inv_mj;
                    if (inv_sum > 1e-6f) {
                        const float corr = std::min(best_pen * 0.35f, 1.5f) / inv_sum;
                        sep_dx_[i] -= best_nx * corr * inv_mi;
                        sep_dy_[i] -= best_ny * corr * inv_mi;
                        sep_dz_[i] -= best_nz * corr * inv_mi;
                        sep_dx_[j] += best_nx * corr * inv_mj;
                        sep_dy_[j] += best_ny * corr * inv_mj;
                        sep_dz_[j] += best_nz * corr * inv_mj;
                    }
                }
            }

            k = group_end;
        }
    }

    // Apply bounded 3D per-entity positional separation (prevents multi-contact overshoot / tunneling).
    constexpr float kMaxSepPerTick = 1.5f;
    constexpr float kMaxSepSq = kMaxSepPerTick * kMaxSepPerTick;
    for (uint32_t i = 0; i < count; ++i) {
        float sdx = sep_dx_[i];
        float sdy = sep_dy_[i];
        float sdz = sep_dz_[i];
        const float mag_sq = sdx * sdx + sdy * sdy + sdz * sdz;
        if (mag_sq <= 1e-10f) {
            continue;
        }
        if (mag_sq > kMaxSepSq) {
            const float scale = kMaxSepPerTick / std::sqrt(mag_sq);
            sdx *= scale;
            sdy *= scale;
            sdz *= scale;
        }
        const float sep_x = apply_topology_coord(pool_.x[i] + sdx, world_w, topo);
        const float sep_y = apply_topology_coord(pool_.y[i] + sdy, world_h, topo);
        if (!fields_.is_rock_at(sep_x, sep_y)) {
            pool_.x[i] = sep_x;
            pool_.y[i] = sep_y;
            const float min_z = fields_.sample_height(sep_x, sep_y) +
                                std::max(0.5f, pool_.blueprint[i].segments[0].radius_y);
            pool_.z[i] = std::max(min_z, pool_.z[i] + sdz);
        }
    }

    // ------------------------------------------------------------------------
    // Step 2B: Segment severing, disconnection pruning & CoM physics recompute.
    // ------------------------------------------------------------------------
    for (uint32_t i = 0; i < count; ++i) {
        if (body_dirty_[i] == 0U) {
            continue;
        }
        BodyState& b = pool_.body[i];
        const BodyBlueprint& bp = pool_.blueprint[i];

        if (b.segment_hp[0] <= 0.0f) {
            pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] | kEntityFlagPendingDeath);
            b.total_hp = 0.0f;
            pool_.hp[i] = 0.0f;
            continue;
        }

        float severed_bio = 0.0f;
        bool any_severed = false;
        for (uint32_t k = 1; k < bp.count; ++k) {
            if (b.is_segment_grown(k) && b.segment_hp[k] <= 0.0f) {
                b.grown_mask &= ~(1U << k);
                b.segment_hp[k] = 0.0f;
                severed_bio += segment_biomass_cost(bp.segments[k]);
                ++total_cells_severed_;
                any_severed = true;
            }
        }

        if (any_severed) {
            float detached_bio = 0.0f;
            const uint32_t pruned = prune_disconnected_segments(b, bp, detached_bio);
            total_cells_severed_ += pruned;

            const float drop_bio = std::min(pool_.biomass[i], severed_bio + detached_bio);
            if (drop_bio > 0.0f && fields_.deposit_detritus(pool_.x[i], pool_.y[i], drop_bio)) {
                pool_.biomass[i] = std::max(0.0f, pool_.biomass[i] - drop_bio);
            }

            const Vec3 d_com = recompute_body_physics(b, bp, config_.linear_drag);
            if (d_com.length_sq() > 1e-8f) {
                const Quat q_s = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
                const Vec3 world_shift = q_s.rotate_vec(d_com);
                const float cand_x = apply_topology_coord(pool_.x[i] + world_shift.x, world_w, topo);
                const float cand_y = apply_topology_coord(pool_.y[i] + world_shift.y, world_h, topo);
                if (!fields_.is_rock_at(cand_x, cand_y)) {
                    pool_.x[i] = cand_x;
                    pool_.y[i] = cand_y;
                    const float min_z = fields_.sample_height(cand_x, cand_y) +
                                        std::max(0.5f, bp.segments[0].radius_y);
                    pool_.z[i] = std::max(min_z, pool_.z[i] + world_shift.z);
                }
            }
            pool_.sync_body_scalars(i);
        } else {
            // Only HP changed; refresh total_hp quickly.
            float sum_hp = 0.0f;
            for (uint32_t k = 0; k < bp.count; ++k) {
                if (b.is_segment_grown(k)) {
                    sum_hp += b.segment_hp[k];
                }
            }
            b.total_hp = sum_hp;
            pool_.hp[i] = std::clamp(sum_hp, 0.0f, pool_.max_hp[i]);
        }
    }

    // ------------------------------------------------------------------------
    // Step 2C: Resolve active Grip latches (Host parasite siphon, Rock anchor, CarryObject).
    // ------------------------------------------------------------------------
    for (uint32_t i = 0; i < count; ++i) {
        const LatchType lt = pool_.latch_type[i];
        if (lt == LatchType::None) {
            continue;
        }
        const bool is_dead = (pool_.flags[i] & kEntityFlagPendingDeath) != 0U;
        const bool is_dormant = (pool_.flags[i] & kEntityFlagDormant) != 0U;
        const uint8_t lcell = pool_.latch_local_cell[i];
        if (lt == LatchType::CarryObject) {
            const bool want_carry = clamp_finite(pool_.actuators[i].carry, 0.0f, 1.0f) > 0.40f;
            const bool carry_valid = !is_dead && !is_dormant && pool_.stun_ticks[i] == 0U && want_carry &&
                                     pool_.body[i].is_segment_grown(lcell) &&
                                     pool_.blueprint[i].segments[lcell].type == OrganType::Grip &&
                                     world_objects_.is_alive(pool_.carried_object_handle[i]);
            if (!carry_valid) {
                release_carried_object(i);
                continue;
            }
            const uint32_t od = world_objects_.resolve_dense(pool_.carried_object_handle[i]);
            if (od != WorldObjectHandle::kInvalidSlot) {
                const float obj_mass = std::max(0.05f, world_objects_.biomass[od]);
                const float mass_scale = pool_.mass[i] / (pool_.mass[i] + obj_mass * 1.35f);
                pool_.force_x[i] *= mass_scale;
                pool_.force_y[i] *= mass_scale;
                pool_.force_z[i] *= mass_scale;
                const float carry_damp = std::exp(-std::min(8.0f, obj_mass * 1.4f) * dt);
                pool_.vx[i] *= carry_damp;
                pool_.vy[i] *= carry_damp;
                pool_.vz[i] *= carry_damp;
            }
            continue;
        }
        const bool want_latch = clamp_finite(pool_.actuators[i].latch, 0.0f, 1.0f) > 0.5f;
        const bool dormant_breaks_latch = is_dormant && (lt == LatchType::Host);
        const bool grip_valid = !is_dead && !dormant_breaks_latch && want_latch &&
                                pool_.body[i].is_segment_grown(lcell) &&
                                pool_.blueprint[i].segments[lcell].type == OrganType::Grip;

        if (!grip_valid) {
            pool_.latch_type[i] = LatchType::None;
            pool_.latch_target[i] = kInvalidHandle;
            continue;
        }

        if (lt == LatchType::Host) {
            const uint32_t h = pool_.resolve_dense(pool_.latch_target[i]);
            const uint8_t hcell = pool_.latch_host_cell[i];
            if (h == EntityHandle::kInvalidSlot || h == i ||
                (pool_.flags[h] & kEntityFlagPendingDeath) != 0U ||
                !pool_.body[h].is_segment_grown(hcell)) {
                pool_.latch_type[i] = LatchType::None;
                pool_.latch_target[i] = kInvalidHandle;
                continue;
            }

            const Quat q_p = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
            const Quat q_h = Quat::from_euler_yxz(pool_.yaw[h], pool_.pitch[h], pool_.roll[h]);
            const Vec3 p_off = q_p.rotate_vec(pool_.body[i].poses[lcell].local_mid());
            const Vec3 h_off = q_h.rotate_vec(pool_.body[h].poses[hcell].local_mid());
            const Vec2 delta_xy = shortest_delta_vec(
                {pool_.x[i], pool_.y[i]}, {pool_.x[h], pool_.y[h]}, world_w, world_h, topo
            );
            const Vec3 gap{
                delta_xy.x + h_off.x - p_off.x,
                delta_xy.y + h_off.y - p_off.y,
                (pool_.z[h] - pool_.z[i]) + h_off.z - p_off.z
            };
            const float gap_d = gap.length();
            const float r_loc = segment_bounding_radius(pool_.blueprint[i].segments[lcell]);
            const float r_host = segment_bounding_radius(pool_.blueprint[h].segments[hcell]);
            const float max_tether = 4.5f * (r_loc + r_host) * 0.5f;

            if (gap_d > max_tether) {
                pool_.latch_type[i] = LatchType::None;
                pool_.latch_target[i] = kInvalidHandle;
                continue;
            }

            // 3D velocity matching + firm tether pull toward host contact point.
            const float target_gap = r_loc + r_host;
            if (gap_d > target_gap && gap_d > 1e-4f) {
                const float pull = (gap_d - target_gap) * 36.0f;
                const float inv_g = 1.0f / gap_d;
                pool_.force_x[i] += gap.x * inv_g * pull * pool_.mass[i];
                pool_.force_y[i] += gap.y * inv_g * pull * pool_.mass[i];
                pool_.force_z[i] += gap.z * inv_g * pull * pool_.mass[i];
            }
            pool_.vx[i] = pool_.vx[i] * 0.25f + pool_.vx[h] * 0.75f;
            pool_.vy[i] = pool_.vy[i] * 0.25f + pool_.vy[h] * 0.75f;
            pool_.vz[i] = pool_.vz[i] * 0.25f + pool_.vz[h] * 0.75f;

            // Siphon energy (and tiny strictly-conserved biomass) from host to parasite!
            if (config_.enable_ecology) {
                const float siphoned_e = std::min(pool_.energy[h], config_.parasite_siphon_rate * dt);
                if (siphoned_e > 0.0f) {
                    pool_.energy[h] -= siphoned_e;
                    pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + siphoned_e * 0.90f);
                }
                const float host_spare_bio = std::max(0.0f, pool_.biomass[h] - 0.5f * pool_.body[h].living_biomass);
                const float para_room_bio = std::max(0.0f, pool_.body[i].max_biomass - pool_.biomass[i]);
                const float siphoned_bio = std::min({0.05f * dt, host_spare_bio, para_room_bio});
                if (siphoned_bio > 0.0f) {
                    pool_.biomass[h] -= siphoned_bio;
                    pool_.biomass[i] += siphoned_bio;
                }
            }
        } else if (lt == LatchType::Rock) {
            const Vec2 d_anc_xy = shortest_delta_vec(
                {pool_.x[i], pool_.y[i]}, {pool_.latch_anchor_x[i], pool_.latch_anchor_y[i]},
                world_w, world_h, topo
            );
            const Vec3 d_anc{d_anc_xy.x, d_anc_xy.y, pool_.latch_anchor_z[i] - pool_.z[i]};
            const float anc_dist = d_anc.length();
            if (anc_dist > 3.5f * pool_.radius[i]) {
                pool_.latch_type[i] = LatchType::None;
                continue;
            }
            // Strong 3D holding force & damping countering ambient currents & gravity on cliffs.
            const float anchor_damp = std::exp(-config_.rock_anchor_drag * dt);
            pool_.vx[i] *= anchor_damp;
            pool_.vy[i] *= anchor_damp;
            pool_.vz[i] *= anchor_damp;
            pool_.omega_yaw[i] *= anchor_damp;
            pool_.omega_pitch[i] *= anchor_damp;
            pool_.omega_roll[i] *= anchor_damp;
            pool_.force_x[i] = d_anc.x * 24.0f * pool_.mass[i];
            pool_.force_y[i] = d_anc.y * 24.0f * pool_.mass[i];
            pool_.force_z[i] = d_anc.z * 24.0f * pool_.mass[i];
            pool_.torque_yaw[i] *= 0.1f;
            pool_.torque_pitch[i] *= 0.1f;
            pool_.torque_roll[i] *= 0.1f;
        }
    }

    // ------------------------------------------------------------------------
    // Step 2D: 3D integration, terrain/rock/wall resolution, physiology, growth & spores.
    // ------------------------------------------------------------------------
    const float core_base_upkeep = cell_spec(CellType::Core).basal_upkeep;
    const int grid_w = static_cast<int>(fields_.width());
    const int grid_h = static_cast<int>(fields_.height());
    const float tile_w = fields_.cell_width();
    const float tile_h = fields_.cell_height();
    const float inv_tile_w = 1.0f / tile_w;
    const float inv_tile_h = 1.0f / tile_h;
    const float inv_area_scale = 1.0f / fields_.cell_area_scale();

    // Precompute per-cell living creature occupancy for physical canopy self-shading of autotrophs.
    const size_t fg_cells = static_cast<size_t>(fields_.cell_count());
    if (cell_occupancy_.size() != fg_cells) {
        cell_occupancy_.assign(fg_cells, 0U);
    } else {
        std::fill(cell_occupancy_.begin(), cell_occupancy_.end(), 0U);
    }
    if (config_.enable_ecology && fg_cells > 0U) {
        for (uint32_t i = 0; i < count; ++i) {
            if ((pool_.flags[i] & (kEntityFlagPendingDeath | kEntityFlagSpore)) != 0U) {
                continue;
            }
            int cgx = 0, cgy = 0;
            fields_.world_to_grid(pool_.x[i], pool_.y[i], cgx, cgy);
            const size_t cidx = static_cast<size_t>(cgy) * static_cast<size_t>(grid_w) + static_cast<size_t>(cgx);
            if (cell_occupancy_[cidx] < 65535U) {
                ++cell_occupancy_[cidx];
            }
        }
    }

    // Exact circle-vs-rock-tile-AABB overlap evaluator for multi-segment bodies (handles both
    // interior rock tiles and Bounded world walls in unwrapped coordinates without seam artifacts).
    auto eval_body_rock = [&](
        float px, float py, float cos_a, float sin_a,
        const BodyBlueprint& bp_ref, const BodyState& b_ref,
        bool skip_rocks,
        float& out_push_x, float& out_push_y,
        int& out_center_hits, float& out_max_pen
    ) noexcept {
        out_push_x = 0.0f;
        out_push_y = 0.0f;
        out_center_hits = 0;
        out_max_pen = 0.0f;
        float max_pos_x = 0.0f;
        float min_neg_x = 0.0f;
        float max_pos_y = 0.0f;
        float min_neg_y = 0.0f;

        for (uint32_t k = 0; k < bp_ref.count; ++k) {
            if (!b_ref.is_segment_grown(k)) {
                continue;
            }
            const float cr = (bp_ref.count == 1U) ? b_ref.bounding_radius : segment_bounding_radius(bp_ref.segments[k]);
            const float cr_sq = cr * cr;
            const Vec3 lm = b_ref.poses[k].local_mid();
            const Vec2 off = local_to_world_offset(lm.x, lm.y, cos_a, sin_a);
            const float cx = px + off.x;
            const float cy = py + off.y;

            if ((!skip_rocks && fields_.is_rock_at(cx, cy)) ||
                (bounded && (cx < 0.0f || cx >= world_w || cy < 0.0f || cy >= world_h))) {
                ++out_center_hits;
            }

            const int gx0 = static_cast<int>(std::floor((cx - cr) * inv_tile_w));
            const int gx1 = static_cast<int>(std::floor((cx + cr) * inv_tile_w));
            const int gy0 = static_cast<int>(std::floor((cy - cr) * inv_tile_h));
            const int gy1 = static_cast<int>(std::floor((cy + cr) * inv_tile_h));

            float cell_best_pen = 0.0f;
            float cell_px = 0.0f;
            float cell_py = 0.0f;

            for (int ty = gy0; ty <= gy1; ++ty) {
                for (int tx = gx0; tx <= gx1; ++tx) {
                    const bool out_wall = bounded && (tx < 0 || tx >= grid_w || ty < 0 || ty >= grid_h);
                    if (!out_wall && (skip_rocks || !fields_.is_rock_cell(tx, ty))) {
                        continue;
                    }
                    const float rx0 = static_cast<float>(tx) * tile_w;
                    const float rx1 = rx0 + tile_w;
                    const float ry0 = static_cast<float>(ty) * tile_h;
                    const float ry1 = ry0 + tile_h;

                    const float qx = std::clamp(cx, rx0, rx1);
                    const float qy = std::clamp(cy, ry0, ry1);
                    const float ddx = cx - qx;
                    const float ddy = cy - qy;
                    const float d2 = ddx * ddx + ddy * ddy;
                    if (d2 >= cr_sq) {
                        continue;
                    }

                    float tnx = 0.0f;
                    float tny = 0.0f;
                    float pen = 0.0f;
                    if (d2 > 1e-8f) {
                        const float dist = std::sqrt(d2);
                        tnx = ddx / dist;
                        tny = ddy / dist;
                        pen = cr - dist;
                    } else {
                        // Cell center is inside the solid tile: push out along nearest tile face.
                        const float dl = cx - rx0;
                        const float dr = rx1 - cx;
                        const float db = cy - ry0;
                        const float dt_f = ry1 - cy;
                        float min_fd = dl;
                        tnx = -1.0f;
                        tny = 0.0f;
                        if (dr < min_fd) { min_fd = dr; tnx = 1.0f; tny = 0.0f; }
                        if (db < min_fd) { min_fd = db; tnx = 0.0f; tny = -1.0f; }
                        if (dt_f < min_fd) { min_fd = dt_f; tnx = 0.0f; tny = 1.0f; }
                        pen = cr + min_fd;
                    }

                    if (pen > cell_best_pen) {
                        cell_best_pen = pen;
                        cell_px = tnx * pen;
                        cell_py = tny * pen;
                    }
                }
            }

            if (cell_best_pen > 0.0f) {
                if (cell_best_pen > out_max_pen) {
                    out_max_pen = cell_best_pen;
                }
                if (cell_px > max_pos_x) max_pos_x = cell_px;
                if (cell_px < min_neg_x) min_neg_x = cell_px;
                if (cell_py > max_pos_y) max_pos_y = cell_py;
                if (cell_py < min_neg_y) min_neg_y = cell_py;
            }
        }

        out_push_x = max_pos_x + min_neg_x;
        out_push_y = max_pos_y + min_neg_y;
    };

    for (uint32_t i = 0; i < count; ++i) {
        if ((pool_.flags[i] & kEntityFlagPendingDeath) != 0U) {
            continue;
        }

        ++pool_.age_ticks[i];
        if (pool_.spore_cooldown[i] > 0U) {
            --pool_.spore_cooldown[i];
        }
        if (mated_this_tick_[i] == 0U && pool_.repro_cooldown[i] > 0U) {
            --pool_.repro_cooldown[i];
        }
        if (pool_.stun_ticks[i] > 0U) {
            --pool_.stun_ticks[i];
        }
        if (pool_.web_ticks[i] > 0U) {
            --pool_.web_ticks[i];
        }
        if (pool_.vocal_cooldown[i] > 0U) {
            --pool_.vocal_cooldown[i];
        }
        if (pool_.launch_cooldown[i] > 0U) {
            --pool_.launch_cooldown[i];
        }
        if (pool_.shock_cooldown[i] > 0U) {
            --pool_.shock_cooldown[i];
        }

        const BodyBlueprint& bp = pool_.blueprint[i];
        BodyState& b = pool_.body[i];
        const float inv_m = pool_.inv_mass[i];
        const Vec3 inv_i3 = pool_.inv_inertia_3d[i];
        const float core_r = std::max(0.5f, segment_bounding_radius(bp.segments[0]));
        const float core_rz = std::max(0.5f, bp.segments[0].radius_y);
        const float water_blend_pre = compute_water_blend(pool_.z[i], sea_z, core_r);
        const float water_drag_scale = config_.water_drag / 1.6f;
        const float terr_z_pre = fields_.sample_height(pool_.x[i], pool_.y[i]);
        const bool grounded_pre = (pool_.limb_contact_frac[i] > 0.01f) || (pool_.z[i] <= terr_z_pre + core_rz + 0.85f);

        const bool is_webbed = (pool_.web_ticks[i] > 0U);
        const float web_drag_mult = is_webbed ? 4.0f : 1.0f;
        const float web_sticky_add = is_webbed ? 3.5f : 0.0f;
        const float base_xy_drag = pool_.drag[i] * (0.45f + 0.55f * water_blend_pre * water_drag_scale);
        const float land_fric_drag = (grounded_pre && water_blend_pre < 0.5f)
            ? (0.30f * config_.ground_friction * (1.0f - water_blend_pre) * (1.0f - 0.65f * pool_.limb_contact_frac[i]))
            : 0.0f;
        const float xy_drag_factor = std::exp(-((base_xy_drag + land_fric_drag) * web_drag_mult + web_sticky_add) * dt);
        const float z_drag_factor = std::exp(-(pool_.drag[i] * (0.35f + 0.85f * water_blend_pre * water_drag_scale) * web_drag_mult + web_sticky_add) * dt);

        float vx = (pool_.vx[i] + pool_.force_x[i] * inv_m * dt) * xy_drag_factor;
        float vy = (pool_.vy[i] + pool_.force_y[i] * inv_m * dt) * xy_drag_factor;
        float vz = (pool_.vz[i] + pool_.force_z[i] * inv_m * dt) * z_drag_factor;
        float omega = (pool_.omega_yaw[i] + pool_.torque_yaw[i] * inv_i3.z * dt) * ang_drag_factor;
        float omega_p = (pool_.omega_pitch[i] + pool_.torque_pitch[i] * inv_i3.y * dt) * ang_drag_factor;
        float omega_r = (pool_.omega_roll[i] + pool_.torque_roll[i] * inv_i3.x * dt) * ang_drag_factor;

        const float speed_sq = vx * vx + vy * vy + vz * vz;
        if (speed_sq > max_speed_sq && speed_sq > 0.0f) {
            const float s = max_speed / std::sqrt(speed_sq);
            vx *= s;
            vy *= s;
            vz *= s;
        }
        omega = std::clamp(omega, -max_omega, max_omega);
        omega_p = std::clamp(omega_p, -max_omega, max_omega);
        omega_r = std::clamp(omega_r, -max_omega, max_omega);

        const float old_x = pool_.x[i];
        const float old_y = pool_.y[i];
        const float old_angle = pool_.yaw[i];
        float nx = old_x + vx * dt;
        float ny = old_y + vy * dt;
        float nz = pool_.z[i] + vz * dt;
        float new_angle = wrap_angle(old_angle + omega * dt);
        const float new_pitch = std::clamp(pool_.pitch[i] + omega_p * dt, -1.25f, 1.25f);
        const float new_roll = std::clamp(pool_.roll[i] + omega_r * dt, -1.25f, 1.25f);

        // Apply world topology for center (with gentle soft-containment near Bounded edges).
        if (bounded) {
            const float r = std::min(pool_.radius[i], 0.45f * std::min(world_w, world_h));
            if (pool_.latch_type[i] != LatchType::Rock) {
                const float soft_m = std::min(r * 1.6f, 0.25f * std::min(world_w, world_h));
                if (nx < soft_m) {
                    vx += (soft_m - nx) * 4.0f * dt;
                } else if (nx > world_w - soft_m) {
                    vx -= (nx - (world_w - soft_m)) * 4.0f * dt;
                }
                if (ny < soft_m) {
                    vy += (soft_m - ny) * 4.0f * dt;
                } else if (ny > world_h - soft_m) {
                    vy -= (ny - (world_h - soft_m)) * 4.0f * dt;
                }
            }
            if (nx < r) {
                nx = r;
                if (vx < 0.0f) vx = -vx * 0.5f;
                pool_.touched_rock[i] = 1U;
            } else if (nx > world_w - r) {
                nx = world_w - r;
                if (vx > 0.0f) vx = -vx * 0.5f;
                pool_.touched_rock[i] = 1U;
            }
            if (ny < r) {
                ny = r;
                if (vy < 0.0f) vy = -vy * 0.5f;
                pool_.touched_rock[i] = 1U;
            } else if (ny > world_h - r) {
                ny = world_h - r;
                if (vy > 0.0f) vy = -vy * 0.5f;
                pool_.touched_rock[i] = 1U;
            }
            nx = clamp_coord(nx, world_w);
            ny = clamp_coord(ny, world_h);
        } else {
            nx = wrap_coord(nx, world_w);
            ny = wrap_coord(ny, world_h);
        }

        // Resolve center rock barrier collisions (altitude-aware: flyers above terrain_z + kRockBarrierHeight soar over rocks).
        const bool overflying_rock = (nz - core_rz) > (fields_.sample_height(nx, ny) + kRockBarrierHeight);
        if (!overflying_rock && fields_.is_rock_at(nx, ny)) {
            pool_.touched_rock[i] = 1U;
            const bool can_slide_x = !fields_.is_rock_at(nx, old_y);
            const bool can_slide_y = !fields_.is_rock_at(old_x, ny);
            if (can_slide_x && !can_slide_y) {
                ny = old_y;
                vy = -vy * 0.4f;
            } else if (can_slide_y && !can_slide_x) {
                nx = old_x;
                vx = -vx * 0.4f;
            } else {
                nx = old_x;
                ny = old_y;
                vx = -vx * 0.4f;
                vy = -vy * 0.4f;
            }
        }

        // Multi-segment exact circle-vs-rock-tile-AABB collision resolution.
        float cos_na = std::cos(new_angle);
        float sin_na = std::sin(new_angle);

        if (b.grown_count > 1U) {
            // Fast bounding-box pre-check: skip per-segment AABB checks if no solid tile is near the body!
            const float br = b.bounding_radius;
            const int bgx0 = static_cast<int>(std::floor((nx - br) * inv_tile_w));
            const int bgx1 = static_cast<int>(std::floor((nx + br) * inv_tile_w));
            const int bgy0 = static_cast<int>(std::floor((ny - br) * inv_tile_h));
            const int bgy1 = static_cast<int>(std::floor((ny + br) * inv_tile_h));
            bool near_any_solid = bounded && (bgx0 < 0 || bgx1 >= grid_w || bgy0 < 0 || bgy1 >= grid_h);
            if (!near_any_solid && !overflying_rock) {
                for (int ty = bgy0; ty <= bgy1 && !near_any_solid; ++ty) {
                    for (int tx = bgx0; tx <= bgx1; ++tx) {
                        if (fields_.is_rock_cell(tx, ty)) {
                            near_any_solid = true;
                            break;
                        }
                    }
                }
            }

            if (near_any_solid) {
                float push_x = 0.0f;
                float push_y = 0.0f;
                int center_hits = 0;
                float max_pen = 0.0f;
                bool had_overlap = false;

                for (int iter = 0; iter < 2; ++iter) {
                    eval_body_rock(nx, ny, cos_na, sin_na, bp, b, overflying_rock, push_x, push_y, center_hits, max_pen);
                    if (max_pen <= 1e-4f) {
                        break;
                    }
                    had_overlap = true;
                    pool_.touched_rock[i] = 1U;
                    const float plen_sq = push_x * push_x + push_y * push_y;
                    if (plen_sq > 1e-8f) {
                        const float cand_x = apply_topology_coord(nx + push_x, world_w, topo);
                        const float cand_y = apply_topology_coord(ny + push_y, world_h, topo);
                        if (overflying_rock || !fields_.is_rock_at(cand_x, cand_y)) {
                            nx = cand_x;
                            ny = cand_y;
                        }
                        const float plen = std::sqrt(plen_sq);
                        const float pnx = push_x / plen;
                        const float pny = push_y / plen;
                        const float vn = vx * pnx + vy * pny;
                        if (vn < 0.0f) {
                            vx -= 1.3f * vn * pnx;
                            vy -= 1.3f * vn * pny;
                        }
                    } else {
                        break;
                    }
                }

                // Re-check after pushout; if any peripheral segment center is still inside rock (e.g., from
                // fast rotation or entering a narrow corridor), block rotation and/or translation cleanly!
                if (had_overlap) {
                    eval_body_rock(nx, ny, cos_na, sin_na, bp, b, overflying_rock, push_x, push_y, center_hits, max_pen);
                    if (center_hits > 0) {
                        pool_.touched_rock[i] = 1U;
                        const float cos_oa = std::cos(old_angle);
                        const float sin_oa = std::sin(old_angle);

                        float op_x = 0.0f, op_y = 0.0f, op_pen = 0.0f;
                        int old_hits = 0;
                        eval_body_rock(old_x, old_y, cos_oa, sin_oa, bp, b, overflying_rock, op_x, op_y, old_hits, op_pen);

                        bool resolved = false;
                        // 1) Try blocking rotation only (keep translation).
                        if (std::abs(wrap_angle(new_angle - old_angle)) > 1e-5f) {
                            float tpx = 0.0f, tpy = 0.0f, tpen = 0.0f;
                            int thits = 0;
                            eval_body_rock(nx, ny, cos_oa, sin_oa, bp, b, overflying_rock, tpx, tpy, thits, tpen);
                            if (thits < center_hits) {
                                new_angle = old_angle;
                                cos_na = cos_oa;
                                sin_na = sin_oa;
                                omega *= -0.3f;
                                center_hits = thits;
                                resolved = (thits == 0);
                            }
                        }
                        // 2) Try blocking translation only (keep rotation).
                        if (!resolved) {
                            float tpx = 0.0f, tpy = 0.0f, tpen = 0.0f;
                            int thits = 0;
                            eval_body_rock(old_x, old_y, cos_na, sin_na, bp, b, overflying_rock, tpx, tpy, thits, tpen);
                            if (thits < center_hits) {
                                nx = old_x;
                                ny = old_y;
                                vx *= -0.35f;
                                vy *= -0.35f;
                                center_hits = thits;
                                resolved = (thits == 0);
                            }
                        }
                        // 3) Revert both if the previous pose was strictly cleaner.
                        if (!resolved && old_hits < center_hits) {
                            nx = old_x;
                            ny = old_y;
                            new_angle = old_angle;
                            cos_na = cos_oa;
                            sin_na = sin_oa;
                            vx *= -0.35f;
                            vy *= -0.35f;
                            omega *= -0.3f;
                        }
                    }
                }
            }
        }

        // Final rock containment guarantee for center (skipped when overflying above rock barrier).
        if (!overflying_rock && fields_.is_rock_at(nx, ny)) {
            nx = old_x;
            ny = old_y;
            vx *= -0.3f;
            vy *= -0.3f;
        }

        // 3D terrain penetration resolution & height ceiling clamp.
        const float terr_z_now = fields_.sample_height(nx, ny);
        const float core_min_z = terr_z_now + core_rz;
        const float max_world_z = std::max(sea_z, terr_z_now) + std::max(64.0f, 0.75f * config_.terrain_height_scale);
        if (nz < core_min_z) {
            nz = core_min_z;
            const Vec3 n_t = fields_.sample_normal(nx, ny);
            const float sl_t = fields_.sample_slope(nx, ny);
            const float mu_s = (b.type_counts[static_cast<uint8_t>(OrganType::Grip)] > 0U) ? 0.85f : 0.42f;
            if (sl_t <= mu_s * std::max(0.05f, n_t.z)) {
                if (vz < 0.0f) {
                    vz = 0.0f;
                }
            } else {
                const float vn_t = vx * n_t.x + vy * n_t.y + vz * n_t.z;
                if (vn_t < 0.0f) {
                    vx -= n_t.x * vn_t * 1.05f;
                    vy -= n_t.y * vn_t * 1.05f;
                    vz -= n_t.z * vn_t * 1.05f;
                }
            }
        } else if (nz > max_world_z) {
            nz = max_world_z;
            if (vz > 0.0f) {
                vz = 0.0f;
            }
        }

        const Quat q_new = Quat::from_euler_yxz(new_angle, new_pitch, new_roll);

        // Post-resolution Grip rock/cliff/seafloor anchor detection (always records a clean 3D anchor!).
        const bool is_spore = (pool_.flags[i] & kEntityFlagSpore) != 0U;
        const bool dormant = (pool_.flags[i] & kEntityFlagDormant) != 0U;
        const bool want_latch = clamp_finite(pool_.actuators[i].latch, 0.0f, 1.0f) > 0.5f;
        if (!is_spore && !dormant && want_latch &&
            pool_.latch_type[i] == LatchType::None &&
            b.type_counts[static_cast<uint8_t>(OrganType::Grip)] > 0U) {
            for (uint32_t k = 0; k < bp.count; ++k) {
                if (!b.is_segment_grown(k) || bp.segments[k].type != OrganType::Grip) {
                    continue;
                }
                const float seg_r = segment_bounding_radius(bp.segments[k]);
                const float probe_r = std::max(2.0f, seg_r) * 2.2f;
                const Vec3 off = q_new.rotate_vec(b.poses[k].local_mid());
                const Vec3 tip_off = q_new.rotate_vec(b.poses[k].local_tip);
                const float cx = nx + off.x;
                const float cy = ny + off.y;
                const Vec3 gdir = (q_new * b.poses[k].local_orient).forward();
                bool near_rock = fields_.is_rock_at(cx + gdir.x * probe_r, cy + gdir.y * probe_r) ||
                                 fields_.is_rock_at(cx + probe_r, cy) ||
                                 fields_.is_rock_at(cx - probe_r, cy) ||
                                 fields_.is_rock_at(cx, cy + probe_r) ||
                                 fields_.is_rock_at(cx, cy - probe_r);
                if (!near_rock && bounded &&
                    (cx < probe_r || cx > world_w - probe_r ||
                     cy < probe_r || cy > world_h - probe_r)) {
                    near_rock = true;
                }
                // Steep terrain cliff grip or ventral underwater seafloor holdfast (e.g. KelpAutotroph, ArmoredScavenger).
                if (!near_rock) {
                    const float tip_x = nx + tip_off.x;
                    const float tip_y = ny + tip_off.y;
                    const float tip_z = nz + tip_off.z;
                    const float tip_tz = fields_.sample_height(tip_x, tip_y);
                    const bool touching_substrate = (tip_z <= tip_tz + seg_r + 1.5f);
                    const bool steep_cliff = fields_.sample_slope(tip_x, tip_y) >= 0.38f;
                    const bool ventral_holdfast = (gdir.z < -0.35f) && (fields_.sample_effective_water_depth(tip_x, tip_y) > 0.5f);
                    if (touching_substrate && (steep_cliff || ventral_holdfast)) {
                        near_rock = true;
                    }
                }
                if (near_rock) {
                    pool_.latch_type[i] = LatchType::Rock;
                    pool_.latch_local_cell[i] = static_cast<uint8_t>(k);
                    pool_.latch_anchor_x[i] = nx;
                    pool_.latch_anchor_y[i] = ny;
                    pool_.latch_anchor_z[i] = nz;
                    break;
                }
            }
        }

        pool_.x[i] = nx;
        pool_.y[i] = ny;
        pool_.z[i] = nz;
        pool_.vx[i] = vx;
        pool_.vy[i] = vy;
        pool_.vz[i] = vz;
        pool_.omega_yaw[i] = omega;
        pool_.omega_pitch[i] = omega_p;
        pool_.omega_roll[i] = omega_r;
        pool_.yaw[i] = new_angle;
        pool_.pitch[i] = new_pitch;
        pool_.roll[i] = new_roll;
        pool_.gait_phase[i] = next_gait_phase_[i];

        const ActuatorState& act = pool_.actuators[i];
        const PhysiologyTraits& tr = pool_.traits[i];

        // Commit active coloration in Phase 2 (so Phase 1 Eye queries read an immutable RGB snapshot).
        if (is_spore || dormant) {
            pool_.color_r[i] = tr.base_r;
            pool_.color_g[i] = tr.base_g;
            pool_.color_b[i] = tr.base_b;
        } else {
            const float sr = clamp_finite(act.color_shift_r, -1.0f, 1.0f);
            const float sg = clamp_finite(act.color_shift_g, -1.0f, 1.0f);
            const float sb = clamp_finite(act.color_shift_b, -1.0f, 1.0f);
            const float gl = clamp_finite(act.color_glow, 0.0f, 1.0f);
            pool_.color_r[i] = std::clamp(tr.base_r + 0.45f * sr + 0.35f * gl, 0.0f, 1.0f);
            pool_.color_g[i] = std::clamp(tr.base_g + 0.45f * sg + 0.35f * gl, 0.0f, 1.0f);
            pool_.color_b[i] = std::clamp(tr.base_b + 0.45f * sb + 0.35f * gl, 0.0f, 1.0f);
        }

        // Commit PheromoneGland emissions in deterministic entity order.
        if (!is_spore && !dormant &&
            b.type_counts[static_cast<uint8_t>(OrganType::PheromoneGland)] > 0U) {
            for (uint32_t k = 0; k < bp.count; ++k) {
                if (!b.is_segment_grown(k) || bp.segments[k].type != OrganType::PheromoneGland) {
                    continue;
                }
                const uint32_t ch = static_cast<uint32_t>(bp.segments[k].param % 3U);
                const float req = clamp_finite(act.pheromone_emit[ch], 0.0f, 1.0f);
                if (req > 0.01f) {
                    const float emit_amt = req * 15.0f * dt;
                    const float cost = req * config_.pheromone_emit_cost * dt;
                    if (!config_.enable_ecology || pool_.energy[i] > cost + 0.25f) {
                        const Vec3 off = q_new.rotate_vec(b.poses[k].local_mid());
                        fields_.emit_pheromone(ch, nx + off.x, ny + off.y, emit_amt);
                        if (config_.enable_ecology) {
                            pool_.energy[i] -= cost;
                        }
                    }
                }
            }
        }

        if (config_.enable_ecology) {
        // --------------------------------------------------------------------
        // Spore lifecycle vs Active/Dormant ecological metabolism.
        // --------------------------------------------------------------------
        if (is_spore) {
            pool_.energy[i] -= 0.10f * config_.basal_energy_burn * dt;
            if (pool_.age_ticks[i] >= config_.spore_min_drift_ticks) {
                const bool favorable_food = (pool_.sensed_sunlight[i] >= 0.20f) ||
                                            (pool_.sensed_plant[i] >= 0.15f) ||
                                            (pool_.sensed_nutrient[i] >= 0.30f);
                const bool favorable_temp = std::abs(pool_.sensed_temperature[i] - tr.temp_preference) <= 18.0f;
                if ((favorable_food && favorable_temp) || pool_.age_ticks[i] >= config_.spore_max_drift_ticks) {
                    pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] & ~kEntityFlagSpore);
                }
            }
        } else {
            // Basal upkeep with Kleiber's Law allometric scaling (upkeep^0.75) so complex multi-limbed
            // land/amphibious animals are not disproportionately penalized relative to tiny organisms.
            const float raw_upkeep_ratio = std::max(0.1f, b.total_upkeep / core_base_upkeep);
            const float upkeep_scale = std::pow(raw_upkeep_ratio, 0.75f);
            float basal = config_.basal_energy_burn * upkeep_scale;
            if (dormant) {
                basal *= config_.dormancy_upkeep_scale;
            }
            const float shelter_here = pool_.sensed_shelter[i];
            const float excess_temp = std::max(0.0f, std::abs(pool_.sensed_temperature[i] - tr.temp_preference) - 8.0f) *
                                      (1.0f - 0.50f * shelter_here);
            const float temp_burn = excess_temp * config_.temp_penalty_rate * (dormant ? 0.25f : 1.0f);

            float color_burn = 0.0f;
            if (!dormant) {
                const float c_effort =
                    (std::abs(clamp_finite(act.color_shift_r, -1.0f, 1.0f)) +
                     std::abs(clamp_finite(act.color_shift_g, -1.0f, 1.0f)) +
                     std::abs(clamp_finite(act.color_shift_b, -1.0f, 1.0f))) * (1.0f / 3.0f) +
                    clamp_finite(act.color_glow, 0.0f, 1.0f);
                color_burn = c_effort * config_.color_mod_energy_cost;
            }

            pool_.energy[i] -= (basal + temp_burn + color_burn + pool_.muscle_energy_burn[i]) * dt;

            // Habitat respiration (gills vs amphibious vs lungs) & biome hydration mechanics.
            const float water_blend_now = compute_water_blend(nz, sea_z, core_r);
            const float photo_o2 = (b.type_counts[static_cast<uint8_t>(OrganType::Photosynthesizer)] > 0U)
                ? (0.35f * pool_.sensed_sunlight[i])
                : 0.0f;
            const float breath_cap =
                (1.0f - tr.aquatic_terrestrial) * water_blend_now +
                tr.aquatic_terrestrial * (1.0f - water_blend_now) +
                photo_o2;
            constexpr float kBreathThreshold = 0.30f;
            if (breath_cap >= kBreathThreshold) {
                const float o2_rec = (breath_cap - kBreathThreshold) * 0.45f;
                pool_.oxygen[i] = std::min(1.0f, pool_.oxygen[i] + o2_rec * dt);
            } else if (config_.oxygen_drain_rate > 0.0f) {
                const float deficit = (kBreathThreshold - breath_cap) / kBreathThreshold;
                const float dorm_mod = dormant ? 0.35f : 1.0f;
                pool_.oxygen[i] = std::max(0.0f, pool_.oxygen[i] - config_.oxygen_drain_rate * deficit * dorm_mod * dt);
            }
            if (pool_.oxygen[i] <= 0.05f) {
                const float hypox = (0.05f - pool_.oxygen[i]) / 0.05f;
                b.segment_hp[0] = std::max(0.0f, b.segment_hp[0] - 1.8f * hypox * dt);
                pool_.energy[i] -= 0.8f * hypox * dt;
            }

            const float moist_here = fields_.sample_moisture(nx, ny);
            const BiomeType biome_here = fields_.sample_biome(nx, ny);
            const LocalWeatherSample lw_here = fields_.sample_weather(nx, ny);
            const float liquid_rain = lw_here.precip * (1.0f - 0.65f * lw_here.snow_frac);
            if (water_blend_now > 0.25f || moist_here > 0.68f || liquid_rain > 0.10f) {
                const float rain_rehyd = 0.24f * liquid_rain * (1.0f - 0.45f * shelter_here);
                const float rehyd = 0.28f * water_blend_now + 0.14f * std::max(0.0f, moist_here - 0.55f) + rain_rehyd;
                pool_.hydration[i] = std::min(1.0f, pool_.hydration[i] + rehyd * dt);
            } else if (config_.desiccation_rate > 0.0f) {
                const float biome_dry = (biome_here == BiomeType::Desert)
                    ? 0.22f
                    : ((biome_here == BiomeType::Savanna || biome_here == BiomeType::Volcanic) ? 0.12f : 0.0f);
                const float dryness = std::max(0.0f, 0.58f - moist_here) + biome_dry + 0.30f * lw_here.drought;
                const float heat = std::clamp((pool_.sensed_temperature[i] - 20.0f) / 22.0f, 0.0f, 1.5f);
                const float skin_vuln = 1.0f - 0.72f * tr.aquatic_terrestrial;
                const float dorm_mod = dormant ? 0.30f : 1.0f;
                const float des_rate = config_.desiccation_rate *
                    (dryness * (2.0f + 1.1f * heat)) * skin_vuln * dorm_mod * (1.0f - 0.55f * shelter_here);
                pool_.hydration[i] = std::max(0.0f, pool_.hydration[i] - des_rate * dt);
            }
            if (pool_.hydration[i] < 0.20f) {
                const float dry_stress = (0.20f - pool_.hydration[i]) / 0.20f;
                pool_.energy[i] -= 0.45f * dry_stress * dt;
                if (pool_.hydration[i] <= 0.02f) {
                    b.segment_hp[0] = std::max(0.0f, b.segment_hp[0] - 0.85f * dt);
                }
            }

            // Toxin damage & natural clearance.
            if (pool_.toxin_load[i] > 0.0f) {
                const float res = tr.toxin_resistance;
                const float hp_dmg = pool_.toxin_load[i] * config_.toxin_hp_damage_rate * (1.0f - 0.75f * res) * dt;
                const float e_drain = pool_.toxin_load[i] * config_.toxin_energy_drain_rate * (1.0f - 0.50f * res) * dt;
                b.segment_hp[0] = std::max(0.0f, b.segment_hp[0] - hp_dmg);
                pool_.energy[i] -= e_drain;
                pool_.toxin_load[i] *= std::exp(-(config_.toxin_decay_rate + 0.6f * res) * dt);
                if (pool_.toxin_load[i] < 1e-4f) {
                    pool_.toxin_load[i] = 0.0f;
                }
            }

            // Photosynthesizer solar energy generation (scaled by local sunlight, 3x3 canopy self-shading,
            // autotroph-carnivore diet trade-off, and local nutrient availability; 20% trickle when dormant)
            // plus gradual strictly-conserved dissolved-nutrient uptake into biomass reserves.
            if (b.type_counts[static_cast<uint8_t>(OrganType::Photosynthesizer)] > 0U) {
                const float dorm_scale = dormant ? 0.20f : 1.0f;
                const float photo_diet_eff = 1.0f - 0.75f * tr.diet;
                for (uint32_t k = 0; k < bp.count; ++k) {
                    if (!b.is_segment_grown(k) || bp.segments[k].type != OrganType::Photosynthesizer) {
                        continue;
                    }
                    const Vec3 off = q_new.rotate_vec(b.poses[k].local_mid());
                    const float px_seg = nx + off.x;
                    const float py_seg = ny + off.y;
                    const float cell_sun = fields_.sample_sunlight(px_seg, py_seg);
                    int sgx = 0, sgy = 0;
                    fields_.world_to_grid(px_seg, py_seg, sgx, sgy);
                    uint32_t occ_3x3 = 0U;
                    if (!cell_occupancy_.empty()) {
                        for (int dy = -1; dy <= 1; ++dy) {
                            const int ny_g = sgy + dy;
                            if (bounded && (ny_g < 0 || ny_g >= grid_h)) {
                                continue;
                            }
                            const int wy_g = bounded ? ny_g : ((ny_g % grid_h + grid_h) % grid_h);
                            const size_t row_off = static_cast<size_t>(wy_g) * static_cast<size_t>(grid_w);
                            for (int dx = -1; dx <= 1; ++dx) {
                                const int nx_g = sgx + dx;
                                if (bounded && (nx_g < 0 || nx_g >= grid_w)) {
                                    continue;
                                }
                                const int wx_g = bounded ? nx_g : ((nx_g % grid_w + grid_w) % grid_w);
                                occ_3x3 += cell_occupancy_[row_off + static_cast<size_t>(wx_g)];
                            }
                        }
                    }
                    const float crowd_density = static_cast<float>(occ_3x3) * inv_area_scale;
                    const float plant_density = fields_.sample_plant(px_seg, py_seg) * inv_area_scale;
                    const float nutr_density = fields_.sample_nutrient(px_seg, py_seg) * inv_area_scale;
                    const float canopy_shade = 1.0f / (
                        1.0f + 0.65f * std::max(0.0f, crowd_density - 1.0f) + 0.35f * plant_density
                    );
                    const float nutr_boost = 0.25f + 0.75f * (nutr_density / (nutr_density + 0.25f));
                    const float eff_sun = cell_sun * canopy_shade * nutr_boost * photo_diet_eff;
                    pool_.energy[i] = std::min(
                        pool_.max_energy[i],
                        pool_.energy[i] + eff_sun * config_.photosynthesis_rate * dorm_scale * dt
                    );
                    if (!dormant && cell_sun > 0.05f && pool_.biomass[i] < b.max_biomass) {
                        const float room_bio = b.max_biomass - pool_.biomass[i];
                        if (room_bio > 1e-6f) {
                            const float uptake = fields_.consume_nutrient(
                                px_seg, py_seg, std::min(room_bio, 0.06f * eff_sun * dt)
                            );
                            pool_.biomass[i] += uptake;
                        }
                    }
                }
            }

            // Mouth grazing & scavenging (at Mouth world positions, tuned by diet trait).
            const float ingest_cmd = clamp_finite(act.ingest, 0.0f, 1.0f);
            if (!dormant && b.type_counts[static_cast<uint8_t>(OrganType::Mouth)] > 0U && ingest_cmd > 0.05f) {
                const float herb_eff = 1.0f - 0.80f * tr.diet;
                const float scav_eff = 0.20f + 0.80f * tr.diet;
                const float herb_intake = 0.20f + 0.80f * herb_eff;
                const float scav_intake = 0.20f + 0.80f * scav_eff;
                for (uint32_t k = 0; k < bp.count; ++k) {
                    if (!b.is_segment_grown(k) || bp.segments[k].type != OrganType::Mouth) {
                        continue;
                    }
                    if (pool_.energy[i] >= pool_.max_energy[i] && pool_.biomass[i] >= b.max_biomass) {
                        break;
                    }
                    const Vec3 off = q_new.rotate_vec(b.poses[k].local_mid());
                    const float mx = nx + off.x;
                    const float my = ny + off.y;

                    const float eaten_p = fields_.graze_plant(mx, my, config_.graze_rate * ingest_cmd * herb_intake * dt);
                    const float eaten_d = fields_.consume_detritus(mx, my, config_.graze_rate * ingest_cmd * scav_intake * dt);
                    const float total_eaten = eaten_p + eaten_d;
                    if (total_eaten > 0.0f) {
                        const float gained_e = eaten_p * config_.energy_per_plant * herb_eff +
                                               eaten_d * config_.energy_per_detritus * scav_eff;
                        pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + gained_e);
                        // Assimilate 45% into body biomass; respire/mineralize 55% back to dissolved nutrients.
                        const float assimilated = total_eaten * 0.45f;
                        const float respired = total_eaten - assimilated;
                        pool_.biomass[i] += assimilated;
                        if (respired > 0.0f) {
                            (void)fields_.deposit_nutrient(mx, my, respired);
                        }
                    }
                }

                // Strictly matter-conserving predation on nearby micro-fauna swarms (insects/beetles/plankton).
                if (config_.enable_micro_fauna &&
                    (pool_.energy[i] < pool_.max_energy[i] || pool_.biomass[i] < b.max_biomass)) {
                    const uint32_t midx = pool_.nearest_micro_idx[i];
                    if (midx < micro_pool_.count() && micro_pool_.eaten_flag[midx] == 0U) {
                        const float mdx = shortest_delta(nx, micro_pool_.x[midx], world_w, topo);
                        const float mdy = shortest_delta(ny, micro_pool_.y[midx], world_h, topo);
                        const float mdz = micro_pool_.z[midx] - nz;
                        const float catch_r = pool_.radius[i] + 5.0f;
                        if (mdx * mdx + mdy * mdy + mdz * mdz <= catch_r * catch_r) {
                            const float mbio = micro_pool_.claim_eaten(midx);
                            if (mbio > 0.0f) {
                                const float diet_match = 0.45f + 0.55f * tr.diet;
                                pool_.energy[i] = std::min(
                                    pool_.max_energy[i],
                                    pool_.energy[i] + mbio * config_.micro_eat_energy_scale * diet_match
                                );
                                const float assimilated = mbio * 0.45f;
                                const float respired = mbio - assimilated;
                                pool_.biomass[i] += assimilated;
                                if (respired > 0.0f) {
                                    (void)fields_.deposit_nutrient(nx, ny, respired);
                                }
                            }
                        }
                    }
                }

                // Strictly matter-conserving Mouth feeding on Carcasses, FoodCaches & egg-predation!
                if (config_.enable_world_objects && !world_objects_.empty() &&
                    (pool_.energy[i] < pool_.max_energy[i] || pool_.biomass[i] < b.max_biomass)) {
                    uint32_t oidx = kInvalidObjectIdx;
                    float best_od2 = std::numeric_limits<float>::infinity();
                    world_objects_.query_circle(
                        nx, ny, pool_.radius[i] + 6.0f, config_,
                        [&](uint32_t idx, float odx, float ody, float /*d2_xy*/) {
                            if (world_objects_.biomass[idx] <= 1e-5f) {
                                return;
                            }
                            const ObjectKind okind_c = static_cast<ObjectKind>(world_objects_.kind[idx]);
                            const bool is_own_egg_c = (okind_c == ObjectKind::Egg) &&
                                ((pool_.family_id[i] != 0U && world_objects_.family_id[idx] == pool_.family_id[i]) ||
                                 (world_objects_.parent_id[idx] == pool_.id[i]) ||
                                 (world_objects_.species_id[idx] == pool_.species_id[i] && tr.parental_care >= 0.35f));
                            if (okind_c == ObjectKind::Egg && (is_own_egg_c || tr.diet < 0.38f)) {
                                return;
                            }
                            const float odz = world_objects_.z[idx] - nz;
                            const float bite_r = pool_.radius[i] + world_objects_.radius[idx] + 6.0f;
                            const float d2 = odx * odx + ody * ody + odz * odz;
                            if (d2 <= bite_r * bite_r && (d2 < best_od2 || (d2 == best_od2 && idx < oidx))) {
                                best_od2 = d2;
                                oidx = idx;
                            }
                        }
                    );
                    if (oidx < world_objects_.count()) {
                        const ObjectKind okind = static_cast<ObjectKind>(world_objects_.kind[oidx]);
                        const float bite_req = config_.graze_rate * ingest_cmd * 1.65f * dt;
                        bool destroyed_egg = false;
                        const float eaten_o = world_objects_.consume_biomass(
                            oidx, bite_req, (okind == ObjectKind::Egg) ? &destroyed_egg : nullptr, 0.12f
                        );
                        if (eaten_o > 0.0f) {
                            float e_scale = config_.energy_per_detritus * 1.45f * std::max(0.35f, scav_eff);
                            if (okind == ObjectKind::Egg) {
                                e_scale = config_.energy_per_detritus * 1.60f * std::max(0.45f, scav_eff);
                                if (destroyed_egg) {
                                    ++total_eggs_eaten_;
                                }
                                // Alert parent if nearby during egg raid!
                                const uint32_t ep = pool_.resolve_dense(world_objects_.parent_handle[oidx]);
                                if (ep != EntityHandle::kInvalidSlot && ep < count && ep != i) {
                                    pool_.alarm_level[ep] = 1.0f;
                                    if (config_.enable_social) {
                                        pool_.pack_target[ep] = pool_.handle_at(i);
                                        pool_.pack_target_timer[ep] = 120U;
                                    }
                                }
                            } else if (okind == ObjectKind::FoodCache) {
                                e_scale = std::max(config_.energy_per_plant * herb_eff,
                                                   config_.energy_per_detritus * scav_eff) * 1.25f;
                            }
                            pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + eaten_o * e_scale);
                            const float assimilated = eaten_o * 0.50f;
                            const float respired = eaten_o - assimilated;
                            pool_.biomass[i] += assimilated;
                            if (respired > 0.0f) {
                                (void)fields_.deposit_nutrient(nx, ny, respired);
                            }
                        }
                    }
                }
            } else if (!dormant && (b.grown_count == 1U || b.grown_count < bp.count) &&
                       b.type_counts[static_cast<uint8_t>(OrganType::Mouth)] == 0U &&
                       b.type_counts[static_cast<uint8_t>(OrganType::Photosynthesizer)] == 0U) {
                // Newly germinated zygote or immature juvenile that has not yet grown a Mouth/Photosynthesizer:
                // diet-weighted baseline absorption so non-feeding early segments (Spike/Grip) do not starve
                // without giving carnivore zygotes runaway free herbivory.
                if (pool_.energy[i] < pool_.max_energy[i] || pool_.biomass[i] < b.max_biomass) {
                    const float herb_eff = 1.0f - 0.85f * tr.diet;
                    const float scav_eff = 0.15f + 0.85f * tr.diet;
                    const float p_scale = (b.grown_count == 1U)
                        ? (0.75f * herb_eff + 0.25f)
                        : (0.40f * herb_eff + 0.10f);
                    const float d_scale = (b.grown_count == 1U)
                        ? (0.60f * scav_eff + 0.15f)
                        : (0.50f * scav_eff + 0.10f);
                    const float eaten_p = fields_.graze_plant(nx, ny, config_.graze_rate * p_scale * dt);
                    const float eaten_d = fields_.consume_detritus(nx, ny, config_.graze_rate * d_scale * dt);
                    const float total_eaten = eaten_p + eaten_d;
                    if (total_eaten > 0.0f) {
                        const float gained_e = eaten_p * config_.energy_per_plant * std::max(0.25f, herb_eff) +
                                               eaten_d * config_.energy_per_detritus * std::max(0.25f, scav_eff);
                        pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + gained_e);
                        const float assimilated = total_eaten * 0.45f;
                        const float respired = total_eaten - assimilated;
                        pool_.biomass[i] += assimilated;
                        if (respired > 0.0f) {
                            (void)fields_.deposit_nutrient(nx, ny, respired);
                        }
                    }
                }
            }

            // Strictly conservative mineralized excretion of excess biomass above body storage capacity
            // returns to dissolved nutrients (never back to edible detritus, preventing coprophagy loops).
            if (pool_.biomass[i] > b.max_biomass) {
                const float waste = pool_.biomass[i] - b.max_biomass;
                if (fields_.deposit_nutrient(nx, ny, waste)) {
                    pool_.biomass[i] = b.max_biomass;
                }
            }

            // Per-segment HP regeneration at an energy cost (honors custom max_hp for single-segment entities).
            float total_hp_sum = 0.0f;
            const bool can_regen = !dormant && (pool_.energy[i] > 0.35f * pool_.max_energy[i]);
            for (uint32_t k = 0; k < bp.count; ++k) {
                if (!b.is_segment_grown(k)) {
                    continue;
                }
                const float c_max_hp = (bp.count == 1U) ? b.total_max_hp : segment_max_hp(bp.segments[k]);
                if (can_regen && b.segment_hp[k] < c_max_hp) {
                    const float heal = std::min(c_max_hp - b.segment_hp[k], config_.cell_regen_rate * dt);
                    const float cost = heal * config_.cell_regen_energy_cost;
                    if (pool_.energy[i] > cost + 0.30f * pool_.max_energy[i]) {
                        b.segment_hp[k] += heal;
                        pool_.energy[i] -= cost;
                    }
                }
                total_hp_sum += b.segment_hp[k];
            }
            b.total_hp = total_hp_sum;
            pool_.hp[i] = std::clamp(total_hp_sum, 0.0f, pool_.max_hp[i]);

            // Segment-by-segment growth along genetic blueprint when surplus energy & matter are available.
            // Lower threshold & energy cost for early juvenile buds (<= 2 segments) so newborns mature reliably.
            const float eff_growth_ratio = (b.grown_count <= 2U)
                ? std::min(tr.growth_energy_ratio, 0.45f)
                : tr.growth_energy_ratio;
            const float eff_growth_cost = (b.grown_count <= 2U)
                ? (0.75f * config_.cell_growth_energy_cost)
                : config_.cell_growth_energy_cost;
            if (!dormant && b.grown_count < bp.count &&
                pool_.energy[i] >= pool_.max_energy[i] * eff_growth_ratio &&
                pool_.energy[i] > eff_growth_cost + 2.0f) {
                const uint32_t next_k = find_next_growth_segment(b, bp);
                if (next_k < kMaxBodySegments) {
                    const SegmentGene& ng = bp.segments[next_k];
                    const uint32_t p_idx = static_cast<uint32_t>(std::max<int8_t>(0, ng.parent_idx));
                    const Vec3 pj = b.poses[p_idx].local_joint;
                    const Vec3 pt = b.poses[p_idx].local_tip;
                    const Vec3 j_loc = pj + (pt - pj) * ng.attach_u;
                    const Quat q_loc = (b.poses[p_idx].local_orient *
                                        Quat::from_euler_yxz(ng.attach_yaw, ng.attach_pitch, 0.0f) *
                                        Quat::from_euler_yxz(ng.rest_yaw, ng.rest_pitch, 0.0f)).normalized();
                    const Vec3 m_loc = j_loc + q_loc.forward() * (0.5f * ng.length);
                    const float seg_rad = segment_bounding_radius(ng);
                    const Vec3 cand_off = q_new.rotate_vec(m_loc);
                    const float grow_x = nx + cand_off.x;
                    const float grow_y = ny + cand_off.y;
                    const bool grow_in_bounds = !bounded ||
                        (grow_x >= seg_rad && grow_x <= world_w - seg_rad &&
                         grow_y >= seg_rad && grow_y <= world_h - seg_rad);
                    if (grow_in_bounds && !fields_.is_rock_at(grow_x, grow_y)) {
                        const float seg_bio_cost = segment_biomass_cost(ng);
                        const float surplus_bio = std::max(0.0f, pool_.biomass[i] - b.living_biomass);
                        const float deficit = std::max(0.0f, seg_bio_cost - surplus_bio);
                        const bool has_matter = (deficit <= 1e-6f) || (fields_.nutrient_at(nx, ny) >= deficit);
                        if (has_matter) {
                            if (deficit > 1e-6f) {
                                const float got = fields_.consume_nutrient(nx, ny, deficit);
                                pool_.biomass[i] += got;
                            }
                            pool_.energy[i] -= eff_growth_cost;
                            b.grown_mask |= (1U << next_k);
                            b.segment_hp[next_k] = 0.5f * segment_max_hp(ng);

                            const Vec3 d_com = recompute_body_physics(b, bp, config_.linear_drag);
                            if (d_com.length_sq() > 1e-8f) {
                                const Vec3 shift = q_new.rotate_vec(d_com);
                                const float sx = apply_topology_coord(pool_.x[i] + shift.x, world_w, topo);
                                const float sy = apply_topology_coord(pool_.y[i] + shift.y, world_h, topo);
                                if (!fields_.is_rock_at(sx, sy)) {
                                    pool_.x[i] = sx;
                                    pool_.y[i] = sy;
                                    const float min_z_g = fields_.sample_height(sx, sy) + core_rz;
                                    pool_.z[i] = std::max(min_z_g, pool_.z[i] + shift.z);
                                }
                            }
                            pool_.sync_body_scalars(i);
                            ++total_cells_grown_;
                        }
                    }
                }
            }

            // Asexual mitosis / budding reproduction (1-segment mutated zygote).
            const float asex_bias = 1.0f + 0.25f * (tr.mating_preference - 0.5f);
            const float req_asex_e = std::max(
                config_.repro_min_energy * asex_bias,
                pool_.max_energy[i] * tr.repro_energy_ratio * asex_bias
            );
            const float core_rad = segment_bounding_radius(bp.segments[0]);
            if (config_.enable_reproduction && !dormant && act.want_reproduce_asexual &&
                mated_this_tick_[i] == 0U && pool_.repro_cooldown[i] == 0U &&
                pool_.age_ticks[i] >= config_.repro_min_age_ticks &&
                pool_.energy[i] >= req_asex_e &&
                (pool_.count() + pending_births_.size()) < pool_.capacity()) {
                const float spawn_dist = b.bounding_radius + core_rad * 1.4f;
                const std::array<Vec2, 4> dirs = {{
                    {-cos_na, -sin_na},
                    {-sin_na, cos_na},
                    {sin_na, -cos_na},
                    {cos_na, sin_na},
                }};
                float sx = 0.0f;
                float sy = 0.0f;
                Vec2 chosen_dir = dirs[0];
                bool spot_ok = false;
                for (const Vec2& d : dirs) {
                    const float raw_x = pool_.x[i] + d.x * spawn_dist;
                    const float raw_y = pool_.y[i] + d.y * spawn_dist;
                    if (bounded && (raw_x < core_rad || raw_x > world_w - core_rad ||
                                    raw_y < core_rad || raw_y > world_h - core_rad)) {
                        continue;
                    }
                    const float wx = apply_topology_coord(raw_x, world_w, topo);
                    const float wy = apply_topology_coord(raw_y, world_h, topo);
                    if (!fields_.is_rock_at(wx, wy)) {
                        sx = wx;
                        sy = wy;
                        chosen_dir = d;
                        spot_ok = true;
                        break;
                    }
                }
                if (spot_ok) {
                    const float zygote_bio = organ_spec(OrganType::Core).biomass_cost;
                    const float surplus_bio = std::max(0.0f, pool_.biomass[i] - b.living_biomass);
                    const float deficit = std::max(0.0f, zygote_bio - surplus_bio);
                    if (deficit <= 1e-6f || fields_.nutrient_at(sx, sy) >= deficit) {
                        float from_grid = 0.0f;
                        if (deficit > 1e-6f) {
                            from_grid = fields_.consume_nutrient(sx, sy, deficit);
                        }
                        const float from_parent = std::min(pool_.biomass[i], std::max(0.0f, zygote_bio - from_grid));
                        const float child_bio = from_grid + from_parent;
                        if (child_bio > 1e-6f) {
                            pool_.biomass[i] -= from_parent;
                            const float invested = std::min(
                                pool_.energy[i] * tr.offspring_energy_share,
                                std::max(0.0f, pool_.energy[i] - 0.5f)
                            );
                            pool_.energy[i] -= invested;
                            pool_.repro_cooldown[i] = config_.repro_cooldown_ticks;

                            Rng asex_rng(derive_seed(config_.seed, tick_, pool_.id[i] ^ 0xA5E41337ULL));
                            Genome child_g = extract_genome(i);
                            const uint32_t mut_cnt = mutate_genome(
                                child_g, asex_rng, config_.mutation_rate_scale
                            );

                            PendingBirth pb{};
                            pb.kind = BirthKind::Asexual;
                            pb.parent_species_id = pool_.species_id[i];
                            pb.mutation_events = mut_cnt;
                            pb.desc.x = sx;
                            pb.desc.y = sy;
                            pb.desc.z = pool_.z[i];
                            pb.desc.yaw = wrap_angle(new_angle + asex_rng.uniform_f32(-0.6f, 0.6f));
                            pb.desc.vx = pool_.vx[i] + chosen_dir.x * 6.0f;
                            pb.desc.vy = pool_.vy[i] + chosen_dir.y * 6.0f;
                            pb.desc.vz = pool_.vz[i];
                            pb.desc.omega_yaw = 0.0f;
                            pb.desc.species_id = pool_.species_id[i];
                            pb.desc.flags = kEntityFlagAlive;
                            pb.desc.use_blueprint = true;
                            pb.desc.blueprint = child_g.blueprint;
                            pb.desc.use_brain = true;
                            pb.desc.brain = child_g.brain;
                            pb.desc.generation = pool_.generation[i] + 1U;
                            pb.desc.initial_grown_segments = 1U;
                            pb.desc.drag_scale = config_.linear_drag;
                            pb.desc.traits = child_g.traits;
                            pb.desc.use_traits_color = true;
                            pb.desc.parent_id = pool_.id[i];
                            pb.desc.sex = (child_g.traits.sexual_dimorphism < 0.25f)
                                ? BiologicalSex::Hermaphrodite
                                : (asex_rng.chance(0.5f) ? BiologicalSex::Male : BiologicalSex::Female);
                            if (config_.enable_social && tr.parental_care >= 0.25f) {
                                if (pool_.family_id[i] == 0U) {
                                    pool_.family_id[i] = static_cast<uint32_t>(pool_.id[i]);
                                }
                                pb.desc.family_id = pool_.family_id[i];
                                pb.desc.family_parent = pool_.handle_at(i);
                                pb.desc.group_id = pool_.group_id[i];
                                pb.desc.social_role = SocialRole::Juvenile;
                            }
                            const bool parent_auto =
                                (b.type_counts[static_cast<uint8_t>(OrganType::Photosynthesizer)] > 0U);
                            const float fix_cost = parent_auto ? 0.0f : (from_grid * 6.0f);
                            pb.desc.energy = std::max(2.0f, invested * 0.72f - fix_cost);
                            pb.desc.biomass = child_bio;
                            pb.lay_as_egg = config_.enable_world_objects && (tr.oviparity >= 0.50f);
                            pending_births_.push_back(pb);
                        } else if (from_grid > 0.0f) {
                            (void)fields_.deposit_detritus(sx, sy, from_grid);
                        }
                    }
                }
            }

            // Spore / Egg Sac propagule launch (mutated drifting zygote).
            if (!dormant && act.want_spore && pool_.spore_cooldown[i] == 0U &&
                b.type_counts[static_cast<uint8_t>(OrganType::SporeSac)] > 0U &&
                pool_.energy[i] >= pool_.max_energy[i] * tr.spore_energy_ratio &&
                pool_.energy[i] > config_.spore_launch_energy + 4.0f &&
                (pool_.count() + pending_births_.size()) < pool_.capacity()) {
                uint32_t sac_k = kMaxBodySegments;
                for (uint32_t k = 0; k < bp.count; ++k) {
                    if (b.is_segment_grown(k) && bp.segments[k].type == OrganType::SporeSac) {
                        sac_k = k;
                        break;
                    }
                }
                if (sac_k < kMaxBodySegments) {
                    const Vec3 sac_off = q_new.rotate_vec(b.poses[sac_k].local_mid());
                    const Vec3 wdir = (q_new * b.poses[sac_k].local_orient)
                                          .forward()
                                          .normalized({cos_na, sin_na, 0.0f});
                    const float sac_rad = segment_bounding_radius(bp.segments[sac_k]);
                    const float launch_off = sac_rad * 2.2f;
                    const float raw_sx = pool_.x[i] + sac_off.x + wdir.x * launch_off;
                    const float raw_sy = pool_.y[i] + sac_off.y + wdir.y * launch_off;
                    const float raw_sz = pool_.z[i] + sac_off.z + wdir.z * launch_off;
                    const bool spore_in_bounds = !bounded ||
                        (raw_sx >= core_rad && raw_sx <= world_w - core_rad &&
                         raw_sy >= core_rad && raw_sy <= world_h - core_rad);
                    const float sx = apply_topology_coord(raw_sx, world_w, topo);
                    const float sy = apply_topology_coord(raw_sy, world_h, topo);
                    if (spore_in_bounds && !fields_.is_rock_at(sx, sy)) {
                        const float spore_bio = organ_spec(OrganType::Core).biomass_cost;
                        const float surplus_bio = std::max(0.0f, pool_.biomass[i] - b.living_biomass);
                        const float deficit = std::max(0.0f, spore_bio - surplus_bio);
                        const bool has_matter = (deficit <= 1e-6f) || (fields_.nutrient_at(sx, sy) >= deficit);
                        if (has_matter) {
                            float from_grid = 0.0f;
                            if (deficit > 1e-6f) {
                                from_grid = fields_.consume_nutrient(sx, sy, deficit);
                            }
                            const float from_parent = std::min(pool_.biomass[i], std::max(0.0f, spore_bio - from_grid));
                            const float total_spore_bio = from_grid + from_parent;
                            if (total_spore_bio > 1e-6f) {
                                pool_.biomass[i] -= from_parent;
                                pool_.energy[i] -= config_.spore_launch_energy;
                                pool_.spore_cooldown[i] = config_.spore_cooldown_ticks;

                                Rng spore_rng(derive_seed(config_.seed, tick_, pool_.id[i] ^ 0x5902E133ULL));
                                Genome spore_g = extract_genome(i);
                                const uint32_t mut_cnt = mutate_genome(
                                    spore_g, spore_rng, config_.mutation_rate_scale
                                );

                                const float spore_core_rz = std::max(0.5f, spore_g.blueprint.segments[0].radius_y);
                                const float spore_terr_z = fields_.sample_height(sx, sy);
                                const float spore_max_z = std::max(sea_z, spore_terr_z) +
                                                          std::max(64.0f, 0.75f * config_.terrain_height_scale);

                                PendingBirth pb{};
                                pb.kind = BirthKind::Spore;
                                pb.parent_species_id = pool_.species_id[i];
                                pb.mutation_events = mut_cnt;
                                pb.desc.x = sx;
                                pb.desc.y = sy;
                                pb.desc.z = std::clamp(raw_sz, spore_terr_z + spore_core_rz, spore_max_z);
                                pb.desc.yaw = new_angle;
                                pb.desc.vx = pool_.vx[i] + wdir.x * config_.spore_launch_speed;
                                pb.desc.vy = pool_.vy[i] + wdir.y * config_.spore_launch_speed;
                                pb.desc.vz = pool_.vz[i] + wdir.z * config_.spore_launch_speed + 2.0f;
                                pb.desc.omega_yaw = 0.0f;
                                pb.desc.species_id = pool_.species_id[i];
                                pb.desc.flags = static_cast<uint8_t>(kEntityFlagAlive | kEntityFlagSpore);
                                pb.desc.use_blueprint = true;
                                pb.desc.blueprint = spore_g.blueprint;
                                pb.desc.use_brain = true;
                                pb.desc.brain = spore_g.brain;
                                pb.desc.generation = pool_.generation[i] + 1U;
                                pb.desc.initial_grown_segments = 1U;
                                pb.desc.drag_scale = config_.linear_drag;
                                pb.desc.traits = spore_g.traits;
                                pb.desc.use_traits_color = true;
                                pb.desc.parent_id = pool_.id[i];
                                pb.desc.energy = config_.spore_launch_energy * 0.70f;
                                pb.desc.biomass = total_spore_bio;
                                pending_births_.push_back(pb);
                            } else if (from_grid > 0.0f) {
                                (void)fields_.deposit_detritus(sx, sy, from_grid);
                            }
                        }
                    }
                }
            }
        }

        // Social timers, alarm propagation, pack target broadcast & strictly matter-conserving parental care.
        if (config_.enable_social) {
            if (sparred_this_tick_[i] == 0U && pool_.dominance_cooldown[i] > 0U) {
                --pool_.dominance_cooldown[i];
            }
            if (pool_.pack_target_timer[i] > 0U) {
                --pool_.pack_target_timer[i];
                if (pool_.pack_target_timer[i] == 0U) {
                    pool_.pack_target[i] = kInvalidHandle;
                }
            }
            if (pool_.dominance_elo[i] != 0.0f) {
                pool_.dominance_elo[i] *= std::exp(-0.02f * dt);
                if (std::abs(pool_.dominance_elo[i]) < 1e-4f) {
                    pool_.dominance_elo[i] = 0.0f;
                }
            }

            // Alarm decay, herd alarm pickup, and visual predator threat spike.
            float al = pool_.alarm_level[i] * std::exp(-0.45f * dt);
            al = std::max(al, pool_.sensed_group_alarm[i] * 0.80f);
            if (!is_spore && !dormant) {
                if (act.social_signal > 0.55f && tr.diet < 0.50f) {
                    al = std::max(al, 0.75f);
                }
                const VisionReading& vis_i = pool_.vision[i].threat_or_prey;
                if (vis_i.target_class == VisionTargetClass::Creature &&
                    vis_i.social_rel == VisionSocialRelation::PreyOrThreat &&
                    vis_i.target_dense < count) {
                    if (tr.diet < 0.45f && pool_.traits[vis_i.target_dense].diet > 0.65f) {
                        al = 1.0f;
                    }
                    if (tr.diet >= 0.50f && tr.pack_coordination >= 0.30f &&
                        (!pool_.is_alive(pool_.pack_target[i]) || pool_.pack_target_timer[i] < 60U)) {
                        pool_.pack_target[i] = pool_.handle_at(vis_i.target_dense);
                        pool_.pack_target_timer[i] = 120U;
                    }
                }
            }
            pool_.alarm_level[i] = (al < 1e-4f) ? 0.0f : std::min(1.0f, al);

            // Propagate Alpha's pack target to nearby coordinating packmates.
            if (!is_spore && !dormant && pool_.group_id[i] != 0U &&
                tr.pack_coordination >= 0.30f && !pool_.is_alive(pool_.pack_target[i])) {
                const uint32_t alpha_idx = pool_.resolve_dense(pool_.group_alpha[i]);
                if (alpha_idx != EntityHandle::kInvalidSlot && alpha_idx < count &&
                    alpha_idx != i && pool_.is_alive(pool_.pack_target[alpha_idx])) {
                    const Vec2 da = shortest_delta_vec(
                        {pool_.x[i], pool_.y[i]}, {pool_.x[alpha_idx], pool_.y[alpha_idx]},
                        world_w, world_h, topo
                    );
                    const float lim = 1.4f * config_.social_radius;
                    if (da.length_sq() <= lim * lim) {
                        pool_.pack_target[i] = pool_.pack_target[alpha_idx];
                        pool_.pack_target_timer[i] = std::min(pool_.pack_target_timer[alpha_idx], 120U);
                    }
                }
            }

            // Parental provisioning (strictly matter-conserving) & juvenile maturation.
            if (pool_.social_role[i] == SocialRole::Juvenile) {
                const bool matured =
                    (pool_.age_ticks[i] >= config_.juvenile_bond_max_age_ticks) ||
                    (b.grown_count >= bp.count && pool_.age_ticks[i] >= config_.repro_min_age_ticks);
                if (matured) {
                    pool_.social_role[i] = (pool_.group_id[i] != 0U)
                        ? ((tr.diet >= 0.55f && tr.pack_coordination >= 0.35f) ? SocialRole::Hunter : SocialRole::Follower)
                        : SocialRole::Solitary;
                    pool_.family_parent[i] = kInvalidHandle;
                } else {
                    const uint32_t p = pool_.resolve_dense(pool_.family_parent[i]);
                    if (p == EntityHandle::kInvalidSlot || p == i || p >= count ||
                        (pool_.flags[p] & kEntityFlagPendingDeath) != 0U) {
                        pool_.family_parent[i] = kInvalidHandle;
                    } else if (config_.enable_ecology && !is_spore && !dormant &&
                               (pool_.flags[p] & (kEntityFlagDormant | kEntityFlagSpore)) == 0U) {
                        const Vec2 dp = shortest_delta_vec(
                            {pool_.x[i], pool_.y[i]}, {pool_.x[p], pool_.y[p]},
                            world_w, world_h, topo
                        );
                        const float feed_lim = 3.8f * (pool_.radius[p] + pool_.radius[i]);
                        if (dp.length_sq() <= feed_lim * feed_lim) {
                            const bool parent_willing =
                                (pool_.traits[p].parental_care >= 0.28f) ||
                                (pool_.actuators[p].share_care > 0.35f);
                            const bool parent_has_surplus = (pool_.energy[p] > 0.52f * pool_.max_energy[p]);
                            const bool juv_needs_e = (pool_.energy[i] < 0.72f * pool_.max_energy[i]);
                            const bool juv_needs_b =
                                (pool_.biomass[i] < b.living_biomass + 0.50f) &&
                                (pool_.biomass[i] < b.max_biomass);
                            if (parent_willing && parent_has_surplus && (juv_needs_e || juv_needs_b)) {
                                float dE = 0.0f;
                                if (juv_needs_e) {
                                    const float parent_sur_e = std::max(0.0f, pool_.energy[p] - 0.48f * pool_.max_energy[p]);
                                    const float juv_need_e = std::max(0.0f, 0.80f * pool_.max_energy[i] - pool_.energy[i]);
                                    dE = std::min({
                                        config_.parental_feed_rate * (0.5f + pool_.traits[p].parental_care) * dt,
                                        parent_sur_e,
                                        juv_need_e
                                    });
                                }
                                float dB = 0.0f;
                                if (juv_needs_b) {
                                    const float parent_sur_b = std::max(0.0f, pool_.biomass[p] - pool_.body[p].living_biomass);
                                    const float juv_room_b = std::max(
                                        0.0f,
                                        std::min(b.max_biomass, b.living_biomass + 0.55f) - pool_.biomass[i]
                                    );
                                    dB = std::min({config_.parental_biomass_feed_rate * dt, parent_sur_b, juv_room_b});
                                }
                                if (dE > 1e-6f || dB > 1e-6f) {
                                    pool_.energy[p] -= dE;
                                    pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + dE * 0.95f);
                                    // Exact zero-drift closed-system biomass transfer:
                                    pool_.biomass[p] -= dB;
                                    pool_.biomass[i] += dB;
                                    if ((pool_.social_activity_flags[p] & kSocialActivityFeeding) == 0U) {
                                        ++total_parental_feeds_;
                                    }
                                    pool_.social_activity_flags[p] = static_cast<uint8_t>(
                                        pool_.social_activity_flags[p] | kSocialActivityFeeding
                                    );
                                    pool_.social_activity_flags[i] = static_cast<uint8_t>(
                                        pool_.social_activity_flags[i] | kSocialActivityFeeding
                                    );
                                }
                            }
                        }
                    }
                    // Cultural transmission: bonded juveniles softly imitate nearby mentor's learned plastic synapses.
                    apply_juvenile_social_learning(i, count, dt);
                }
            }
        }

        // Death check: Core destroyed or starved.
        if (pool_.energy[i] <= 0.0f || b.segment_hp[0] <= 0.0f || pool_.hp[i] <= 0.0f) {
            pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] | kEntityFlagPendingDeath);
        }
        } // end if (config_.enable_ecology)

        if ((pool_.flags[i] & kEntityFlagPendingDeath) == 0U) {
            pool_.display_cached[i] = std::max(
                clamp_finite(act.display, 0.0f, 1.0f),
                clamp_finite(act.court, 0.0f, 1.0f) * 0.85f
            );
            pool_.glow_cached[i] = clamp_finite(act.color_glow, 0.0f, 1.0f);
            update_entity_courtship_scores(i, dt, !is_spore && !dormant);
            // Finalize deterministic post-commit 3D world poses so post-step inspection,
            // next-tick narrowphase, and .ccworld save/load reload are 100% bitwise identical.
            sync_entity_poses(i);

            // Emit deterministic acoustic / vibration pulses for next-tick Phase 1A sensing.
            // Slow creeping emits zero noise (emergent ambush & stealth).
            if (!is_spore && !dormant) {
                const bool manual_ctrl = (pool_.flags[i] & kEntityFlagManualControl) != 0U;
                const float eff_drive = (std::abs(act.gait_drive) > 1e-6f || !manual_ctrl) ? act.gait_drive : act.thrust;
                const float spd = std::sqrt(
                    pool_.vx[i] * pool_.vx[i] + pool_.vy[i] * pool_.vy[i] + pool_.vz[i] * pool_.vz[i]
                );
                const float drive_mag = std::abs(eff_drive);
                const bool is_uw = (pool_.z[i] < sea_z);
                const float wing_flap_bonus = (b.total_wing_area > 2.0f && !is_uw &&
                    pool_.z[i] > fields_.sample_height(pool_.x[i], pool_.y[i]) + 2.5f)
                    ? (0.20f * drive_mag)
                    : 0.0f;

                // Active social alarm / rally call emission (high priority).
                if (config_.enable_social && act.social_signal > 0.55f) {
                    const bool is_alarm_call = (tr.diet < 0.50f) || (pool_.alarm_level[i] > 0.45f);
                    AcousticEvent cev{};
                    cev.x = pool_.x[i];
                    cev.y = pool_.y[i];
                    cev.z = pool_.z[i];
                    cev.intensity = is_alarm_call ? 0.70f : 0.62f;
                    cev.radius = config_.social_radius * (is_alarm_call ? 0.95f : 0.90f);
                    cev.pitch = is_alarm_call ? 0.85f : 0.55f;
                    cev.source_id = pool_.id[i];
                    cev.species_id = pool_.species_id[i];
                    cev.group_id = pool_.group_id[i];
                    cev.family_id = pool_.family_id[i];
                    cev.kind = is_alarm_call ? SoundKind::Alarm : SoundKind::Rally;
                    cev.is_underwater = is_uw ? 1U : 0U;
                    (void)acoustics_.emit(cev);
                }

                // Passive movement vibration (reserves headroom for active calls & combat impacts).
                constexpr uint32_t kAcousticCallReserve = 128U;
                if (acoustics_.count() + kAcousticCallReserve < acoustics_.capacity() &&
                    (spd >= 3.5f || drive_mag >= 0.30f || wing_flap_bonus > 0.08f)) {
                    const float mass_f = std::clamp(std::sqrt(std::max(0.25f, pool_.mass[i])) * 0.50f, 0.50f, 1.80f);
                    const float noise = std::clamp(
                        (std::max(0.0f, spd - 3.0f) / 28.0f * (0.45f + 0.55f * drive_mag) + wing_flap_bonus) * mass_f,
                        0.0f, 1.0f
                    );
                    if (noise > 0.05f) {
                        AcousticEvent mev{};
                        mev.x = pool_.x[i];
                        mev.y = pool_.y[i];
                        mev.z = pool_.z[i];
                        mev.intensity = noise;
                        mev.radius = config_.sensor_radius * (0.35f + 1.15f * noise);
                        mev.pitch = std::clamp(0.18f + 0.22f * (spd / 35.0f), 0.0f, 1.0f);
                        mev.source_id = pool_.id[i];
                        mev.species_id = pool_.species_id[i];
                        mev.group_id = pool_.group_id[i];
                        mev.family_id = pool_.family_id[i];
                        mev.kind = SoundKind::Movement;
                        mev.is_underwater = is_uw ? 1U : 0U;
                        (void)acoustics_.emit(mev);
                    }
                }

                // Active Milestone B organ triggers (VocalSac, BioLauncher, Electrogen).
                const uint32_t omask = pool_.organ_mask[i];
                const Quat q_ent = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
                const Vec3 ent_pos{pool_.x[i], pool_.y[i], pool_.z[i]};
                const bool court_vocal_req =
                    (clamp_finite(act.court, 0.0f, 1.0f) > 0.55f) && (pool_.alarm_level[i] < 0.35f);
                if (EntityPool::mask_has_organ(omask, OrganType::VocalSac) &&
                    pool_.vocal_cooldown[i] == 0U &&
                    (clamp_finite(act.vocal, 0.0f, 1.0f) > 0.50f || court_vocal_req) &&
                    pool_.energy[i] > 1.2f) {
                    uint8_t vparam = 0U;
                    for (uint32_t k = 0; k < bp.count; ++k) {
                        if (b.is_segment_grown(k) && bp.segments[k].type == OrganType::VocalSac) {
                            vparam = static_cast<uint8_t>(bp.segments[k].param % 3U);
                            break;
                        }
                    }
                    if (court_vocal_req &&
                        clamp_finite(act.vocal, 0.0f, 1.0f) <= 0.50f) {
                        vparam = 1U; // Courtship song triggered via O_COURT
                    }
                    pending_effect_triggers_.push_back(PendingEffectTrigger{
                        OrganTriggerKind::VocalSac, i, vparam, static_cast<uint8_t>(is_uw ? 1U : 0U),
                        ent_pos, q_ent.forward()
                    });
                }
                if (EntityPool::mask_has_organ(omask, OrganType::BioLauncher) &&
                    pool_.launch_cooldown[i] == 0U &&
                    pool_.stun_ticks[i] == 0U &&
                    clamp_finite(act.launch, 0.0f, 1.0f) > 0.55f &&
                    pool_.energy[i] > 1.8f) {
                    for (uint32_t k = 0; k < bp.count; ++k) {
                        if (b.is_segment_grown(k) && bp.segments[k].type == OrganType::BioLauncher) {
                            const Vec3 tip_w = ent_pos + q_ent.rotate_vec(b.poses[k].local_tip);
                            const Vec3 dir_w = q_ent.rotate_vec(b.poses[k].local_orient.forward()).normalized(q_ent.forward());
                            pending_effect_triggers_.push_back(PendingEffectTrigger{
                                OrganTriggerKind::BioLauncher, i,
                                static_cast<uint8_t>(bp.segments[k].param % 3U),
                                static_cast<uint8_t>(is_uw ? 1U : 0U), tip_w, dir_w
                            });
                            break;
                        }
                    }
                }
                if (EntityPool::mask_has_organ(omask, OrganType::Electrogen) &&
                    pool_.shock_cooldown[i] == 0U &&
                    pool_.stun_ticks[i] == 0U &&
                    clamp_finite(act.shock, 0.0f, 1.0f) > 0.55f &&
                    pool_.energy[i] > 2.2f) {
                    pending_effect_triggers_.push_back(PendingEffectTrigger{
                        OrganTriggerKind::Electrogen, i, 0U, static_cast<uint8_t>(is_uw ? 1U : 0U),
                        ent_pos, q_ent.forward()
                    });
                }
            }
        }
    }

    // Commit Milestone B active organ triggers & step transient WorldEffectPool before death sweep.
    commit_world_effects_and_triggers(dt, sea_z);

    // Commit Milestone C interactive WorldObjects (Carcasses, Eggs, FoodCaches & Grip carrying).
    if (config_.enable_world_objects) {
        commit_world_objects_and_carrying(dt, sea_z, count);
    }

    // ------------------------------------------------------------------------
    // Step 2E: Sweep dead entities in deterministic reverse dense order.
    // ------------------------------------------------------------------------
    for (uint32_t rev = count; rev > 0U; --rev) {
        const uint32_t i = rev - 1U;
        if ((pool_.flags[i] & kEntityFlagPendingDeath) != 0U) {
            if (pool_.latch_type[i] == LatchType::CarryObject) {
                release_carried_object(i);
            }
            if (pack_hit_this_tick_[i] != 0U) {
                ++total_pack_kills_;
            }
            if (pool_.biomass[i] > 0.0f) {
                const bool allow_carcass = config_.enable_world_objects &&
                    ((pool_.flags[i] & kEntityFlagSpore) == 0U) &&
                    (pool_.biomass[i] >= 0.05f);
                spawn_carcass_or_detritus(
                    pool_.x[i], pool_.y[i], pool_.z[i], pool_.biomass[i],
                    pool_.color_r[i], pool_.color_g[i], pool_.color_b[i],
                    pool_.species_id[i], allow_carcass
                );
            }
            phylogeny_.on_entity_died(pool_.species_id[i], tick_);
            pool_.despawn_dense(i);
            ++total_deaths_;
        }
    }

    // ------------------------------------------------------------------------
    // Step 2F: Commit queued births (spores, asexual buds, sexual offspring,
    // egg lays & hatched eggs) in deterministic canonical order.
    // ------------------------------------------------------------------------
    for (PendingBirth& pb : pending_births_) {
        commit_pending_birth(pb);
    }

    if (config_.enable_world_objects) {
        world_objects_.rebuild_spatial_grid(config_);
    }

    if (config_.enable_micro_fauna) {
        micro_pool_.phase2_commit(fields_, config_, tick_);
        micro_pool_.rebuild_spatial_grid(config_);
    }

    // Finalize acoustic spatial index immediately after Phase 2 so live debug inspection
    // matches .ccworld save/reload bitwise and next-tick Phase 1A can query read-only directly.
    acoustics_.rebuild_spatial_grid(config_);
}

void Simulation::apply_cell_combat_fast(
    uint32_t attacker,
    uint8_t att_cell,
    uint32_t defender,
    uint8_t def_cell,
    float nx_att_to_def,
    float ny_att_to_def,
    float nz_att_to_def,
    float closing_speed,
    float dt
) noexcept {
    if (!config_.enable_ecology) {
        return;
    }
    const uint8_t att_flags = pool_.flags[attacker];
    const uint8_t def_flags = pool_.flags[defender];
    if ((att_flags & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) != 0U) {
        return;
    }
    if ((def_flags & kEntityFlagPendingDeath) != 0U) {
        return;
    }
    if (((def_flags & kEntityFlagSpore) != 0U && pool_.parent_id[defender] == pool_.id[attacker] &&
         pool_.age_ticks[defender] < 30U)) {
        return;
    }

    if (config_.enable_social) {
        if (pool_.family_id[attacker] != 0U && pool_.family_id[attacker] == pool_.family_id[defender]) {
            return;
        }
        if (pool_.resolve_dense(pool_.family_parent[attacker]) == defender ||
            pool_.resolve_dense(pool_.family_parent[defender]) == attacker) {
            return;
        }
        if (pool_.group_id[attacker] != 0U && pool_.group_id[attacker] == pool_.group_id[defender] &&
            pool_.sociability_cached[attacker] >= 0.28f) {
            return;
        }
    }

    const SegmentGene& att_gene = pool_.blueprint[attacker].segments[att_cell];
    const SegmentGene& def_gene = pool_.blueprint[defender].segments[def_cell];
    const OrganSpec& def_spec = organ_spec(def_gene.type);
    const float dmg_mult = 1.0f - def_spec.damage_reduction;
    const ActuatorState& att_act = pool_.actuators[attacker];
    const PhysiologyTraits& att_tr = pool_.traits[attacker];
    const PhysiologyTraits& def_tr = pool_.traits[defender];
    const float strike_boost = (att_gene.gp_channel == 2U)
        ? (1.0f + 0.35f * clamp_finite(att_act.limb_action, 0.0f, 1.0f))
        : 1.0f;

    // Constant-time pack flanking bonus using live sensed_kin_density (zero Phase-2 query_circle!).
    float pack_dmg_mult = 1.0f;
    if (config_.enable_social && (att_gene.type == OrganType::Spike || att_gene.type == OrganType::Mouth) &&
        pool_.group_id[attacker] != 0U &&
        pool_.pack_coord_cached[attacker] >= 0.30f && (def_flags & kEntityFlagSpore) == 0U) {
        const uint32_t approx_mates = static_cast<uint32_t>(pool_.sensed_kin_density[attacker] * 6.0f + 0.5f);
        if (approx_mates > 0U) {
            const float raw_bonus =
                static_cast<float>(approx_mates) * config_.pack_flank_damage_bonus +
                ((approx_mates >= 2U) ? 0.10f : 0.0f);
            pack_dmg_mult = 1.0f + std::min(config_.pack_flank_damage_cap, raw_bonus);
            pack_hit_this_tick_[defender] = 1U;
        }
    }

    auto on_melee_hit_social = [&]() noexcept {
        AcousticEvent impact{};
        impact.x = pool_.x[defender];
        impact.y = pool_.y[defender];
        impact.z = pool_.z[defender];
        impact.intensity = 0.72f;
        impact.radius = config_.sensor_radius * 1.15f;
        impact.pitch = 0.45f;
        impact.source_id = pool_.id[attacker];
        impact.species_id = pool_.species_id[attacker];
        impact.group_id = pool_.group_id[attacker];
        impact.family_id = pool_.family_id[attacker];
        impact.kind = SoundKind::Movement;
        impact.is_underwater = (pool_.z[defender] < fields_.effective_sea_level_z()) ? 1U : 0U;
        (void)acoustics_.emit(impact);

        if (!config_.enable_social) {
            return;
        }
        pool_.alarm_level[defender] = 1.0f;
        if (att_tr.diet >= 0.50f && att_tr.pack_coordination >= 0.30f && (def_flags & kEntityFlagSpore) == 0U) {
            pool_.pack_target[attacker] = pool_.handle_at(defender);
            pool_.pack_target_timer[attacker] = 180U;
        }
        if (pool_.social_role[defender] == SocialRole::Juvenile) {
            const uint32_t p = pool_.resolve_dense(pool_.family_parent[defender]);
            if (p != EntityHandle::kInvalidSlot && p != attacker && p != defender && p < pool_.count()) {
                std::atomic_ref<uint32_t>(alert_attacker_dense_[p]).store(attacker, std::memory_order_relaxed);
            }
        }
    };

    if (att_gene.type == OrganType::Spike) {
        const Quat q_att = Quat::from_euler_yxz(pool_.yaw[attacker], pool_.pitch[attacker], pool_.roll[attacker]);
        const Vec3 world_dir = (q_att * pool_.body[attacker].poses[att_cell].local_orient).forward().normalized({1.0f, 0.0f, 0.0f});
        const float align = std::clamp(
            world_dir.x * nx_att_to_def + world_dir.y * ny_att_to_def + world_dir.z * nz_att_to_def,
            0.2f, 1.0f
        );
        const float mass_scale = std::sqrt(std::max(0.25f, pool_.mass[attacker]));
        const float raw_dmg = (config_.spike_base_damage + closing_speed * config_.spike_velocity_damage) *
                              mass_scale * align * strike_boost * pack_dmg_mult * std::min(1.0f, dt * 12.0f + 0.25f);
        const float final_dmg = raw_dmg * dmg_mult;
        if (final_dmg > 0.0f) {
            pool_.body[defender].segment_hp[def_cell] =
                std::max(0.0f, pool_.body[defender].segment_hp[def_cell] - final_dmg);
            if (def_cell == 0U && pool_.body[defender].segment_hp[0] <= 0.0f) {
                pool_.flags[defender] = static_cast<uint8_t>(pool_.flags[defender] | kEntityFlagPendingDeath);
            }
            body_dirty_[defender] = 1U;
            on_melee_hit_social();
        }
    } else if (att_gene.type == OrganType::Mouth) {
        const float ingest = clamp_finite(att_act.ingest, 0.0f, 1.0f);
        if (ingest > 0.05f) {
            const float carn_eff = 0.20f + 0.80f * att_tr.diet;
            const float raw_bite = config_.mouth_bite_rate * ingest * carn_eff * strike_boost * pack_dmg_mult * dt;
            const float final_bite = raw_bite * dmg_mult;
            const float before_hp = pool_.body[defender].segment_hp[def_cell];
            const float dealt = std::min(before_hp, final_bite);
            if (dealt > 0.0f) {
                pool_.body[defender].segment_hp[def_cell] = before_hp - dealt;
                if (def_cell == 0U && pool_.body[defender].segment_hp[0] <= 0.0f) {
                    pool_.flags[defender] = static_cast<uint8_t>(pool_.flags[defender] | kEntityFlagPendingDeath);
                }
                body_dirty_[defender] = 1U;
                pool_.energy[attacker] = std::min(
                    pool_.max_energy[attacker],
                    pool_.energy[attacker] + dealt * config_.mouth_bite_energy_gain * carn_eff
                );
                on_melee_hit_social();
            }
            if (def_gene.type == OrganType::Venom) {
                const float resist = att_tr.toxin_resistance;
                const float dose = config_.venom_base_dose * 0.75f * (1.0f - resist) * std::min(1.0f, dt * 8.0f + 0.15f);
                pool_.toxin_load[attacker] = std::min(100.0f, pool_.toxin_load[attacker] + dose);
            }
        }
    } else if (att_gene.type == OrganType::Venom) {
        const float boost = clamp_finite(att_act.venom, 0.0f, 1.0f);
        const float resist = def_tr.toxin_resistance;
        const float dose = config_.venom_base_dose * (0.45f + 0.55f * boost) *
                           (1.0f - resist) * std::min(1.0f, dt * 8.0f + 0.15f);
        if (dose > 0.0f) {
            pool_.toxin_load[defender] = std::min(100.0f, pool_.toxin_load[defender] + dose);
            if (boost > 0.0f) {
                pool_.energy[attacker] = std::max(0.0f, pool_.energy[attacker] - 0.08f * boost * dt);
            }
        }
    } else if (att_gene.type == OrganType::Grip) {
        const float latch_cmd = clamp_finite(att_act.latch, 0.0f, 1.0f);
        if (latch_cmd > 0.5f && pool_.latch_type[attacker] == LatchType::None &&
            (def_flags & kEntityFlagSpore) == 0U) {
            pool_.latch_type[attacker] = LatchType::Host;
            pool_.latch_target[attacker] = pool_.handle_at(defender);
            pool_.latch_local_cell[attacker] = att_cell;
            pool_.latch_host_cell[attacker] = def_cell;
        }
    }
}

void Simulation::resolve_contact_pair_fast(
    uint32_t i,
    const CellContact* slots,
    uint32_t k,
    uint32_t group_end,
    uint32_t count,
    uint32_t worker_slot,
    std::atomic<uint32_t>& reserved_pop,
    uint64_t& /*local_contests*/,
    uint64_t& local_cleanings
) noexcept {
    const uint32_t j = slots[k].other_dense;
    if (j >= count) {
        return;
    }

    const float dt = config_.dt;
    const float world_w = config_.world_width;
    const float world_h = config_.world_height;
    const Topology topo = config_.topology;
    const bool bounded = (topo == Topology::Bounded);
    const float restitution = config_.restitution;

    const bool latched_pair =
        (pool_.latch_type[i] == LatchType::Host && pool_.resolve_dense(pool_.latch_target[i]) == j) ||
        (pool_.latch_type[j] == LatchType::Host && pool_.resolve_dense(pool_.latch_target[j]) == i);

    auto try_reserve_birth = [&]() noexcept -> bool {
        uint32_t cur = reserved_pop.load(std::memory_order_relaxed);
        while (cur < pool_.capacity()) {
            if (reserved_pop.compare_exchange_weak(cur, cur + 1U, std::memory_order_relaxed, std::memory_order_relaxed)) {
                return true;
            }
        }
        return false;
    };

    bool mated_pair = false;
    if (config_.enable_ecology && config_.enable_reproduction &&
        mated_this_tick_[i] == 0U && mated_this_tick_[j] == 0U &&
        (pool_.flags[i] & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) == 0U &&
        (pool_.flags[j] & (kEntityFlagPendingDeath | kEntityFlagDormant | kEntityFlagSpore)) == 0U &&
        pool_.body[i].segment_hp[0] > 0.0f && pool_.body[j].segment_hp[0] > 0.0f &&
        pool_.actuators[i].want_reproduce_sexual && pool_.actuators[j].want_reproduce_sexual &&
        pool_.repro_cooldown[i] == 0U && pool_.repro_cooldown[j] == 0U &&
        pool_.age_ticks[i] >= config_.repro_min_age_ticks &&
        pool_.age_ticks[j] >= config_.repro_min_age_ticks &&
        (!config_.enable_social || are_sexes_compatible(pool_.sex[i], pool_.sex[j])) &&
        reserved_pop.load(std::memory_order_relaxed) < pool_.capacity()) {
        const float sex_scale = config_.sexual_energy_cost_scale;
        float sex_bias_i = 1.0f - 0.20f * (pool_.traits[i].mating_preference - 0.5f);
        float sex_bias_j = 1.0f - 0.20f * (pool_.traits[j].mating_preference - 0.5f);
        bool alpha_mating_ok = true;
        if (config_.enable_social &&
            ((pool_.sex[i] == BiologicalSex::Female && pool_.sex[j] == BiologicalSex::Male) ||
             (pool_.sex[j] == BiologicalSex::Female && pool_.sex[i] == BiologicalSex::Male))) {
            const uint32_t fem = (pool_.sex[i] == BiologicalSex::Female) ? i : j;
            const uint32_t mal = (fem == i) ? j : i;
            float& mal_bias = (mal == i) ? sex_bias_i : sex_bias_j;
            if (pool_.group_id[fem] != 0U) {
                const uint32_t alpha_idx = pool_.resolve_dense(pool_.group_alpha[fem]);
                if (alpha_idx != EntityHandle::kInvalidSlot && alpha_idx < count &&
                    pool_.sex[alpha_idx] == BiologicalSex::Male) {
                    if (mal == alpha_idx) {
                        mal_bias *= 0.88f;
                    } else {
                        const Vec2 dfa = shortest_delta_vec(
                            {pool_.x[fem], pool_.y[fem]},
                            {pool_.x[alpha_idx], pool_.y[alpha_idx]},
                            world_w, world_h, topo
                        );
                        const float dist_fa = std::hypot(dfa.x, dfa.y);
                        if (dist_fa <= config_.social_radius) {
                            const float mal_dom = std::atomic_ref<const float>(pool_.dominance_score[mal]).load(std::memory_order_relaxed);
                            const float alp_dom = std::atomic_ref<const float>(pool_.dominance_score[alpha_idx]).load(std::memory_order_relaxed);
                            const bool challenger_ok =
                                (mal_dom >= 0.70f * alp_dom) ||
                                (dist_fa > 0.65f * config_.social_radius);
                            if (!challenger_ok) {
                                alpha_mating_ok = false;
                            } else {
                                mal_bias *= 1.45f;
                            }
                        }
                    }
                }
            }
        }
        const float req_i = std::max(
            config_.repro_min_energy * sex_scale * sex_bias_i,
            pool_.max_energy[i] * pool_.traits[i].repro_energy_ratio * sex_scale * sex_bias_i
        );
        const float req_j = std::max(
            config_.repro_min_energy * sex_scale * sex_bias_j,
            pool_.max_energy[j] * pool_.traits[j].repro_energy_ratio * sex_scale * sex_bias_j
        );
        if (alpha_mating_ok && pool_.energy[i] >= req_i && pool_.energy[j] >= req_j) {
            bool has_active_contact = false;
            for (uint32_t m = k; m < group_end; ++m) {
                if (pool_.body[i].is_segment_grown(slots[m].cell_a) &&
                    pool_.body[j].is_segment_grown(slots[m].cell_b) &&
                    pool_.body[i].segment_hp[slots[m].cell_a] > 0.0f &&
                    pool_.body[j].segment_hp[slots[m].cell_b] > 0.0f) {
                    has_active_contact = true;
                    break;
                }
            }
            if (has_active_contact) {
                const float gdist = compute_entity_genome_distance(
                    pool_.blueprint[i], pool_.traits[i], pool_.brain[i],
                    pool_.blueprint[j], pool_.traits[j], pool_.brain[j]
                );
                bool is_courtship_mating = false;
                if (gdist <= config_.mating_distance_threshold &&
                    evaluate_mate_choice(i, j, is_courtship_mating)) {
                    const Vec2 delta_ij = shortest_delta_vec(
                        {pool_.x[i], pool_.y[i]}, {pool_.x[j], pool_.y[j]}, world_w, world_h, topo
                    );
                    const float mid_x = pool_.x[i] + 0.5f * delta_ij.x;
                    const float mid_y = pool_.y[i] + 0.5f * delta_ij.y;
                    const float cell_r = 0.5f * (segment_bounding_radius(pool_.blueprint[i].segments[0]) +
                                                 segment_bounding_radius(pool_.blueprint[j].segments[0]));
                    const float off_d = cell_r * 2.4f;
                    const std::array<Vec2, 5> cand_offs = {{
                        {0.0f, 0.0f}, {off_d, 0.0f}, {-off_d, 0.0f}, {0.0f, off_d}, {0.0f, -off_d},
                    }};
                    float sx = 0.0f;
                    float sy = 0.0f;
                    bool valid_spot = false;
                    for (const Vec2& co : cand_offs) {
                        const float rx = mid_x + co.x;
                        const float ry = mid_y + co.y;
                        if (bounded && (rx < cell_r || rx > world_w - cell_r ||
                                        ry < cell_r || ry > world_h - cell_r)) {
                            continue;
                        }
                        const float wx = apply_topology_coord(rx, world_w, topo);
                        const float wy = apply_topology_coord(ry, world_h, topo);
                        if (!fields_.is_rock_at(wx, wy)) {
                            sx = wx;
                            sy = wy;
                            valid_spot = true;
                            break;
                        }
                    }

                    if (valid_spot && try_reserve_birth()) {
                        const float zygote_bio = cell_spec(CellType::Core).biomass_cost;
                        const float sur_i = std::max(0.0f, pool_.biomass[i] - pool_.body[i].living_biomass);
                        const float sur_j = std::max(0.0f, pool_.biomass[j] - pool_.body[j].living_biomass);
                        const float parent_sur = sur_i + sur_j;
                        const float deficit = std::max(0.0f, zygote_bio - parent_sur);
                        float from_grid = 0.0f;
                        bool matter_ok = true;
                        if (deficit > 1e-6f) {
                            from_grid = fields_.atomic_consume_nutrient(sx, sy, deficit);
                            if (from_grid + 1e-6f < deficit) {
                                if (from_grid > 0.0f) {
                                    (void)fields_.atomic_deposit_nutrient(sx, sy, from_grid);
                                }
                                matter_ok = false;
                            }
                        }
                        if (matter_ok) {
                            float rem_bio = std::max(0.0f, zygote_bio - from_grid);
                            const float take_i = std::min(pool_.biomass[i], std::min(sur_i, 0.5f * rem_bio));
                            rem_bio -= take_i;
                            const float take_j = std::min(pool_.biomass[j], std::min(sur_j, rem_bio));
                            rem_bio -= take_j;
                            const float extra_i = std::min(std::max(0.0f, sur_i - take_i), rem_bio);
                            const float total_take_i = take_i + extra_i;
                            const float total_take_j = take_j;
                            const float child_bio = from_grid + total_take_i + total_take_j;

                            if (child_bio > 1e-6f) {
                                pool_.biomass[i] -= total_take_i;
                                pool_.biomass[j] -= total_take_j;

                                const float share_i = std::min(
                                    pool_.energy[i] * pool_.traits[i].offspring_energy_share * sex_scale,
                                    std::max(0.0f, pool_.energy[i] - 0.5f)
                                );
                                const float share_j = std::min(
                                    pool_.energy[j] * pool_.traits[j].offspring_energy_share * sex_scale,
                                    std::max(0.0f, pool_.energy[j] - 0.5f)
                                );
                                pool_.energy[i] -= share_i;
                                pool_.energy[j] -= share_j;
                                pool_.repro_cooldown[i] = config_.repro_cooldown_ticks;
                                pool_.repro_cooldown[j] = config_.repro_cooldown_ticks;
                                mated_this_tick_[i] = 1U;
                                mated_this_tick_[j] = 1U;
                                mated_pair = true;

                                Rng mate_rng(derive_seed(
                                    config_.seed, tick_,
                                    pool_.id[i] ^ (pool_.id[j] * 0x9E3779B97F4A7C15ULL)
                                ));
                                const Genome ga = extract_genome(i);
                                const Genome gb = extract_genome(j);
                                Genome child_g = crossover_genomes_raw(ga, gb, mate_rng);
                                const uint32_t mut_cnt = mutate_genome(
                                    child_g, mate_rng, config_.mutation_rate_scale
                                );
                                const bool primary_is_i = mate_rng.chance(0.5f);
                                const uint32_t primary_sid = primary_is_i
                                    ? pool_.species_id[i]
                                    : pool_.species_id[j];

                                PendingBirth pb{};
                                pb.kind = BirthKind::Sexual;
                                pb.parent_species_id = primary_sid;
                                pb.mutation_events = mut_cnt;
                                pb.desc.x = sx;
                                pb.desc.y = sy;
                                pb.desc.z = 0.5f * (pool_.z[i] + pool_.z[j]);
                                pb.desc.yaw = mate_rng.uniform_f32(-kPi, kPi);
                                pb.desc.vx = 0.5f * (pool_.vx[i] + pool_.vx[j]);
                                pb.desc.vy = 0.5f * (pool_.vy[i] + pool_.vy[j]);
                                pb.desc.vz = 0.5f * (pool_.vz[i] + pool_.vz[j]);
                                pb.desc.omega_yaw = 0.0f;
                                pb.desc.species_id = primary_sid;
                                pb.desc.flags = kEntityFlagAlive;
                                pb.desc.use_blueprint = true;
                                pb.desc.blueprint = child_g.blueprint;
                                pb.desc.use_brain = true;
                                pb.desc.brain = child_g.brain;
                                pb.desc.generation = std::max(pool_.generation[i], pool_.generation[j]) + 1U;
                                pb.desc.initial_grown_segments = 1U;
                                pb.desc.drag_scale = config_.linear_drag;
                                pb.desc.traits = child_g.traits;
                                pb.desc.use_traits_color = true;
                                pb.desc.parent_id = primary_is_i ? pool_.id[i] : pool_.id[j];
                                pb.desc.sex = (child_g.traits.sexual_dimorphism < 0.25f)
                                    ? BiologicalSex::Hermaphrodite
                                    : (mate_rng.chance(0.5f) ? BiologicalSex::Male : BiologicalSex::Female);
                                if (config_.enable_social) {
                                    uint32_t care_p = EntityHandle::kInvalidSlot;
                                    if (pool_.sex[i] == BiologicalSex::Female && pool_.traits[i].parental_care >= 0.25f) {
                                        care_p = i;
                                    } else if (pool_.sex[j] == BiologicalSex::Female && pool_.traits[j].parental_care >= 0.25f) {
                                        care_p = j;
                                    } else {
                                        const uint32_t p1 = primary_is_i ? i : j;
                                        const uint32_t p2 = primary_is_i ? j : i;
                                        if (pool_.traits[p1].parental_care >= 0.25f) {
                                            care_p = p1;
                                        } else if (pool_.traits[p2].parental_care >= 0.25f) {
                                            care_p = p2;
                                        }
                                    }
                                    if (care_p != EntityHandle::kInvalidSlot) {
                                        if (pool_.family_id[care_p] == 0U) {
                                            pool_.family_id[care_p] = static_cast<uint32_t>(pool_.id[care_p]);
                                        }
                                        pb.desc.family_id = pool_.family_id[care_p];
                                        pb.desc.family_parent = pool_.handle_at(care_p);
                                        pb.desc.group_id = pool_.group_id[care_p];
                                        pb.desc.social_role = SocialRole::Juvenile;
                                    }
                                }
                                const bool parent_auto =
                                    EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Photosynthesizer) ||
                                    EntityPool::mask_has_organ(pool_.organ_mask[j], OrganType::Photosynthesizer);
                                const float fix_cost = parent_auto ? 0.0f : (from_grid * 6.0f);
                                pb.desc.energy = std::max(2.0f, (share_i + share_j) * 0.78f - fix_cost);
                                pb.desc.biomass = child_bio;
                                pb.lay_as_egg = config_.enable_world_objects &&
                                    (0.5f * (pool_.traits[i].oviparity + pool_.traits[j].oviparity) >= 0.50f);
                                pb.is_courtship_mating = is_courtship_mating;
                                tls_pending_births_[worker_slot].push_back(pb);
                            } else {
                                if (from_grid > 0.0f) {
                                    (void)fields_.atomic_deposit_detritus(sx, sy, from_grid);
                                }
                                reserved_pop.fetch_sub(1U, std::memory_order_relaxed);
                            }
                        } else {
                            reserved_pop.fetch_sub(1U, std::memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }

    float best_pen = 0.0f;
    float best_nx = 0.0f;
    float best_ny = 0.0f;
    float best_nz = 0.0f;
    bool sparred_pair = false;
    bool groomed_pair = false;

    if (!mated_pair && !latched_pair && config_.enable_ecology) {
        bool has_live_seg = false;
        for (uint32_t m = k; m < group_end; ++m) {
            if (pool_.body[i].is_cell_grown(slots[m].cell_a) &&
                pool_.body[j].is_cell_grown(slots[m].cell_b) &&
                pool_.body[i].segment_hp[slots[m].cell_a] > 0.0f &&
                pool_.body[j].segment_hp[slots[m].cell_b] > 0.0f) {
                has_live_seg = true;
                break;
            }
        }
        if (has_live_seg && (try_symbiotic_cleaning(i, j, dt) || try_symbiotic_cleaning(j, i, dt))) {
            groomed_pair = true;
            ++local_cleanings;
        }
    }

    const Quat q_ci = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
    const Quat q_cj = Quat::from_euler_yxz(pool_.yaw[j], pool_.pitch[j], pool_.roll[j]);
    const Vec3 wi_right = q_ci.right();
    const Vec3 wi_fwd = q_ci.forward();
    const Vec3 wj_right = q_cj.right();
    const Vec3 wj_fwd = q_cj.forward();

    if (!mated_pair && !groomed_pair && !latched_pair && config_.enable_social) {
        float max_cs = 0.0f;
        float spar_nx = slots[k].nx;
        float spar_ny = slots[k].ny;
        float spar_nz = slots[k].nz;
        bool has_valid_c = false;
        for (uint32_t m = k; m < group_end; ++m) {
            const CellContact& c = slots[m];
            if (!pool_.body[i].is_cell_grown(c.cell_a) || !pool_.body[j].is_cell_grown(c.cell_b)) {
                continue;
            }
            has_valid_c = true;
            const Vec3 n3{c.nx, c.ny, c.nz};
            const float rv_n = (Vec3{pool_.vx[j] - pool_.vx[i], pool_.vy[j] - pool_.vy[i], pool_.vz[j] - pool_.vz[i]}).dot(n3);
            const float cs = std::max(0.0f, -rv_n);
            if (cs >= max_cs) {
                max_cs = cs;
                spar_nx = c.nx;
                spar_ny = c.ny;
                spar_nz = c.nz;
            }
        }
        if (has_valid_c) {
            sparred_pair = try_dominance_spar(i, j, spar_nx, spar_ny, spar_nz, max_cs);
        }
    }

    for (uint32_t m = k; m < group_end; ++m) {
        const CellContact& c = slots[m];
        if (!pool_.body[i].is_cell_grown(c.cell_a) || !pool_.body[j].is_cell_grown(c.cell_b)) {
            continue;
        }

        pool_.touched_entity[i] = 1U;
        pool_.touched_entity[j] = 1U;

        const Vec3 n3{c.nx, c.ny, c.nz};
        const Vec3 ra3{c.rel_ax, c.rel_ay, c.rel_az};
        const Vec3 rb3{c.rel_bx, c.rel_by, c.rel_bz};
        const Vec3 wi_vec = Vec3{0.0f, 0.0f, 1.0f} * pool_.omega_yaw[i] +
                            wi_right * pool_.omega_pitch[i] + wi_fwd * pool_.omega_roll[i];
        const Vec3 wj_vec = Vec3{0.0f, 0.0f, 1.0f} * pool_.omega_yaw[j] +
                            wj_right * pool_.omega_pitch[j] + wj_fwd * pool_.omega_roll[j];
        const Vec3 va = Vec3{pool_.vx[i], pool_.vy[i], pool_.vz[i]} + wi_vec.cross(ra3);
        const Vec3 vb = Vec3{pool_.vx[j], pool_.vy[j], pool_.vz[j]} + wj_vec.cross(rb3);

        const float rv_n = (vb - va).dot(n3);
        const float closing_speed = std::max(0.0f, -rv_n);

        if (!latched_pair) {
            const float inv_mi = pool_.inv_mass[i];
            const float inv_mj = pool_.inv_mass[j];
            const Vec3 inv_i3a = pool_.inv_inertia_3d[i];
            const Vec3 inv_i3b = pool_.inv_inertia_3d[j];

            if (rv_n < 0.0f) {
                const Vec3 rn_a = ra3.cross(n3);
                const Vec3 rn_b = rb3.cross(n3);
                const float rn_ay = rn_a.z;
                const float rn_ap = rn_a.dot(wi_right);
                const float rn_ar = rn_a.dot(wi_fwd);
                const float rn_by = rn_b.z;
                const float rn_bp = rn_b.dot(wj_right);
                const float rn_br = rn_b.dot(wj_fwd);

                const float denom = inv_mi + inv_mj +
                    rn_ay * rn_ay * inv_i3a.z + rn_ap * rn_ap * inv_i3a.y + rn_ar * rn_ar * inv_i3a.x +
                    rn_by * rn_by * inv_i3b.z + rn_bp * rn_bp * inv_i3b.y + rn_br * rn_br * inv_i3b.x;
                if (denom > 1e-6f) {
                    const float j_imp = -(1.0f + restitution) * rv_n / denom;
                    const Vec3 imp = n3 * j_imp;

                    pool_.vx[i] -= imp.x * inv_mi;
                    pool_.vy[i] -= imp.y * inv_mi;
                    pool_.vz[i] -= imp.z * inv_mi;
                    pool_.omega_yaw[i] -= rn_ay * j_imp * inv_i3a.z;
                    pool_.omega_pitch[i] -= rn_ap * j_imp * inv_i3a.y;
                    pool_.omega_roll[i] -= rn_ar * j_imp * inv_i3a.x;

                    pool_.vx[j] += imp.x * inv_mj;
                    pool_.vy[j] += imp.y * inv_mj;
                    pool_.vz[j] += imp.z * inv_mj;
                    pool_.omega_yaw[j] += rn_by * j_imp * inv_i3b.z;
                    pool_.omega_pitch[j] += rn_bp * j_imp * inv_i3b.y;
                    pool_.omega_roll[j] += rn_br * j_imp * inv_i3b.x;
                }
            }

            if (c.penetration > best_pen) {
                best_pen = c.penetration;
                best_nx = c.nx;
                best_ny = c.ny;
                best_nz = c.nz;
            }
        }

        if (!mated_pair && !sparred_pair && !groomed_pair) {
            apply_cell_combat_fast(i, c.cell_a, j, c.cell_b, c.nx, c.ny, c.nz, closing_speed, dt);
            apply_cell_combat_fast(j, c.cell_b, i, c.cell_a, -c.nx, -c.ny, -c.nz, closing_speed, dt);
        }
    }

    if (!latched_pair && best_pen > 0.05f) {
        const float inv_mi = pool_.inv_mass[i];
        const float inv_mj = pool_.inv_mass[j];
        const float inv_sum = inv_mi + inv_mj;
        if (inv_sum > 1e-6f) {
            const float corr = std::min(best_pen * 0.35f, 1.5f) / inv_sum;
            sep_dx_[i] -= best_nx * corr * inv_mi;
            sep_dy_[i] -= best_ny * corr * inv_mi;
            sep_dz_[i] -= best_nz * corr * inv_mi;
            sep_dx_[j] += best_nx * corr * inv_mj;
            sep_dy_[j] += best_ny * corr * inv_mj;
            sep_dz_[j] += best_nz * corr * inv_mj;
        }
    }
}

void Simulation::phase2_fast_parallel_commit() {
    acoustics_.clear();
    pending_effect_triggers_.clear();
    pending_births_.clear();
    const uint32_t count = pool_.count();
    if (count == 0U) {
        const float sea_z0 = fields_.effective_sea_level_z();
        commit_world_effects_and_triggers(config_.dt, sea_z0);
        if (config_.enable_world_objects) {
            commit_world_objects_and_carrying(config_.dt, sea_z0, 0U);
            for (PendingBirth& pb : pending_births_) {
                commit_pending_birth(pb);
            }
            world_objects_.rebuild_spatial_grid(config_);
        }
        acoustics_.rebuild_spatial_grid(config_);
        if (config_.enable_micro_fauna) {
            micro_pool_.phase2_commit(fields_, config_, tick_, &thread_pool_);
            micro_pool_.rebuild_spatial_grid(config_, &thread_pool_, false);
        }
        return;
    }

    const float dt = config_.dt;
    const float world_w = config_.world_width;
    const float world_h = config_.world_height;
    const Topology topo = config_.topology;
    const float max_speed = config_.max_speed;
    const float max_speed_sq = max_speed * max_speed;
    const float max_omega = config_.max_omega;
    const float ang_drag_factor = std::exp(-std::max(0.0f, config_.angular_drag) * dt);
    const bool bounded = (topo == Topology::Bounded);
    const float sea_z = fields_.effective_sea_level_z();

    const uint32_t workers = std::max(1U, thread_pool_.thread_count());
    if (tls_pending_births_.size() < workers) {
        tls_pending_births_.resize(workers);
    }
    for (auto& v : tls_pending_births_) {
        v.clear();
    }
    if (tls_effect_triggers_.size() < workers) {
        tls_effect_triggers_.resize(workers);
    }
    for (auto& v : tls_effect_triggers_) {
        v.clear();
    }
    if (tls_egg_raid_alerts_.size() < workers) {
        tls_egg_raid_alerts_.resize(workers);
    }
    for (auto& v : tls_egg_raid_alerts_) {
        v.clear();
    }
    pending_births_.clear();
    std::atomic<uint32_t> reserved_pop{count};

    // Step 2.0: Parallel per-entity scratch clear & dormancy commit.
    thread_pool_.parallel_for(0, count, 256, [&](size_t beg, size_t end) {
        for (size_t iu = beg; iu < end; ++iu) {
            const uint32_t i = static_cast<uint32_t>(iu);
            body_dirty_[i] = 0U;
            mated_this_tick_[i] = 0U;
            sparred_this_tick_[i] = 0U;
            pack_hit_this_tick_[i] = 0U;
            alert_attacker_dense_[i] = EntityHandle::kInvalidSlot;
            sep_dx_[i] = 0.0f;
            sep_dy_[i] = 0.0f;
            sep_dz_[i] = 0.0f;
            pool_.touched_rock[i] = 0U;
            pool_.touched_entity[i] = 0U;
            pool_.social_activity_flags[i] = 0U;
            pool_.spar_partner[i] = kInvalidHandle;
            if ((pool_.flags[i] & kEntityFlagSpore) == 0U) {
                if (pool_.actuators[i].want_dormant) {
                    pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] | kEntityFlagDormant);
                } else {
                    pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] & ~kEntityFlagDormant);
                }
            }
        }
    });

    // Step 2A: 4-Color Spatial Macro-Tile Parallel Contact Resolution, Mating, Sparring & Combat.
    // Tile span strictly exceeds 4 * R_max (+ even dimensions in Toroidal mode) so same-color tiles
    // are separated by > 4 * R_max and can never touch a common entity j!
    const float min_tile_span = 4.0f * std::max(spatial_hash_.max_entity_radius(), 2.0f) + 8.0f;
    uint32_t tile_cols = std::min<uint32_t>(
        kMaxContactTileDim,
        static_cast<uint32_t>(std::max(1.0f, std::floor(world_w / min_tile_span)))
    );
    uint32_t tile_rows = std::min<uint32_t>(
        kMaxContactTileDim,
        static_cast<uint32_t>(std::max(1.0f, std::floor(world_h / min_tile_span)))
    );
    if (!bounded) {
        tile_cols = (tile_cols >= 2U) ? (tile_cols & ~1U) : 1U;
        tile_rows = (tile_rows >= 2U) ? (tile_rows & ~1U) : 1U;
    }
    if (world_w / static_cast<float>(tile_cols) <= 4.0f * spatial_hash_.max_entity_radius()) {
        tile_cols = 1U;
    }
    if (world_h / static_cast<float>(tile_rows) <= 4.0f * spatial_hash_.max_entity_radius()) {
        tile_rows = 1U;
    }
    const float inv_ctile_w = static_cast<float>(tile_cols) / world_w;
    const float inv_ctile_h = static_cast<float>(tile_rows) / world_h;

    if (count < 64U || workers <= 1U) {
        uint64_t local_contests = 0ULL;
        uint64_t local_cleanings = 0ULL;
        for (uint32_t ent = 0U; ent < count; ++ent) {
            const uint32_t c_cnt = contact_counts_[ent];
            if (c_cnt == 0U) {
                continue;
            }
            const CellContact* slots = contacts_.data() + static_cast<size_t>(ent) * kMaxContactsPerEntity;
            uint32_t k = 0U;
            while (k < c_cnt) {
                const uint32_t j = slots[k].other_dense;
                uint32_t group_end = k + 1U;
                while (group_end < c_cnt && slots[group_end].other_dense == j) {
                    ++group_end;
                }
                resolve_contact_pair_fast(ent, slots, k, group_end, count, 0U, reserved_pop, local_contests, local_cleanings);
                k = group_end;
            }
        }
        total_symbiotic_cleanings_ += local_cleanings;
    } else {
        for (auto& cv : active_tiles_by_color_) {
            cv.clear();
        }
        for (uint32_t i = count; i-- > 0U;) {
            if (contact_counts_[i] == 0U) {
                continue;
            }
            const uint32_t tx = std::min(
                tile_cols - 1U,
                static_cast<uint32_t>(std::max(0, static_cast<int>(std::floor(pool_.x[i] * inv_ctile_w))))
            );
            const uint32_t ty = std::min(
                tile_rows - 1U,
                static_cast<uint32_t>(std::max(0, static_cast<int>(std::floor(pool_.y[i] * inv_ctile_h))))
            );
            const uint32_t tidx = ty * tile_cols + tx;
            const uint32_t prev = contact_tile_heads_[tidx];
            contact_entity_next_[i] = prev;
            contact_tile_heads_[tidx] = i;
            if (prev == EntityHandle::kInvalidSlot) {
                const uint32_t color = (tx & 1U) | ((ty & 1U) << 1U);
                active_tiles_by_color_[color].push_back(tidx);
            }
        }

        for (uint32_t color = 0; color < 4U; ++color) {
            const auto& tiles = active_tiles_by_color_[color];
            if (tiles.empty()) {
                continue;
            }
            thread_pool_.parallel_for_indexed(0, tiles.size(), 4U, [&](uint32_t slot_idx, size_t tbeg, size_t tend) {
                uint64_t local_contests = 0ULL;
                uint64_t local_cleanings = 0ULL;
                const uint32_t wslot = std::min(slot_idx, static_cast<uint32_t>(tls_pending_births_.size() - 1U));
                for (size_t ti = tbeg; ti < tend; ++ti) {
                    const uint32_t tidx = tiles[ti];
                    for (uint32_t ent = contact_tile_heads_[tidx];
                         ent != EntityHandle::kInvalidSlot;
                         ent = contact_entity_next_[ent]) {
                        const uint32_t c_cnt = contact_counts_[ent];
                        const CellContact* slots = contacts_.data() + static_cast<size_t>(ent) * kMaxContactsPerEntity;
                        uint32_t k = 0U;
                        while (k < c_cnt) {
                            const uint32_t j = slots[k].other_dense;
                            uint32_t group_end = k + 1U;
                            while (group_end < c_cnt && slots[group_end].other_dense == j) {
                                ++group_end;
                            }
                            resolve_contact_pair_fast(ent, slots, k, group_end, count, wslot, reserved_pop, local_contests, local_cleanings);
                            k = group_end;
                        }
                    }
                    contact_tile_heads_[tidx] = EntityHandle::kInvalidSlot;
                }
                if (local_cleanings > 0ULL) {
                    std::atomic_ref<uint64_t>(total_symbiotic_cleanings_).fetch_add(local_cleanings, std::memory_order_relaxed);
                }
            });
        }
    }

    // Step 2B: Parallel positional separation + segment severing + Rock latch anchor damping.
    std::atomic<uint32_t> host_latch_cnt{0U};
    thread_pool_.parallel_for(0, count, 128, [&](size_t beg, size_t end) {
        uint64_t local_severed = 0ULL;
        constexpr float kMaxSepPerTick = 1.5f;
        constexpr float kMaxSepSq = kMaxSepPerTick * kMaxSepPerTick;

        for (size_t iu = beg; iu < end; ++iu) {
            const uint32_t i = static_cast<uint32_t>(iu);

            // 1. Apply bounded 3D positional separation.
            float sdx = sep_dx_[i];
            float sdy = sep_dy_[i];
            float sdz = sep_dz_[i];
            const float mag_sq = sdx * sdx + sdy * sdy + sdz * sdz;
            if (mag_sq > 1e-10f) {
                if (mag_sq > kMaxSepSq) {
                    const float scale = kMaxSepPerTick / std::sqrt(mag_sq);
                    sdx *= scale;
                    sdy *= scale;
                    sdz *= scale;
                }
                const float sep_x = apply_topology_coord(pool_.x[i] + sdx, world_w, topo);
                const float sep_y = apply_topology_coord(pool_.y[i] + sdy, world_h, topo);
                if (!fields_.is_rock_at(sep_x, sep_y)) {
                    pool_.x[i] = sep_x;
                    pool_.y[i] = sep_y;
                    const float min_z = fields_.sample_height(sep_x, sep_y) + pool_.core_rz_cached[i];
                    pool_.z[i] = std::max(min_z, pool_.z[i] + sdz);
                }
            }

            // 2. Segment severing & CoM recompute.
            if (body_dirty_[i] != 0U) {
                BodyState& b = pool_.body[i];
                const BodyBlueprint& bp = pool_.blueprint[i];
                if (b.segment_hp[0] <= 0.0f) {
                    pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] | kEntityFlagPendingDeath);
                    b.total_hp = 0.0f;
                    pool_.hp[i] = 0.0f;
                } else {
                    float severed_bio = 0.0f;
                    bool any_severed = false;
                    for (uint32_t k = 1; k < bp.count; ++k) {
                        if (b.is_segment_grown(k) && b.segment_hp[k] <= 0.0f) {
                            b.grown_mask &= ~(1U << k);
                            b.segment_hp[k] = 0.0f;
                            severed_bio += segment_biomass_cost(bp.segments[k]);
                            ++local_severed;
                            any_severed = true;
                        }
                    }
                    if (any_severed) {
                        float detached_bio = 0.0f;
                        const uint32_t pruned = prune_disconnected_segments(b, bp, detached_bio);
                        local_severed += pruned;

                        const float drop_bio = std::min(pool_.biomass[i], severed_bio + detached_bio);
                        if (drop_bio > 0.0f && fields_.atomic_deposit_detritus(pool_.x[i], pool_.y[i], drop_bio)) {
                            pool_.biomass[i] = std::max(0.0f, pool_.biomass[i] - drop_bio);
                        }

                        const Vec3 d_com = recompute_body_physics(b, bp, config_.linear_drag);
                        if (d_com.length_sq() > 1e-8f) {
                            const Quat q_s = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
                            const Vec3 world_shift = q_s.rotate_vec(d_com);
                            const float cand_x = apply_topology_coord(pool_.x[i] + world_shift.x, world_w, topo);
                            const float cand_y = apply_topology_coord(pool_.y[i] + world_shift.y, world_h, topo);
                            if (!fields_.is_rock_at(cand_x, cand_y)) {
                                pool_.x[i] = cand_x;
                                pool_.y[i] = cand_y;
                                const float min_z = fields_.sample_height(cand_x, cand_y) +
                                                    std::max(0.5f, bp.segments[0].radius_y);
                                pool_.z[i] = std::max(min_z, pool_.z[i] + world_shift.z);
                            }
                        }
                        pool_.sync_body_scalars(i);
                        body_dirty_[i] = 2U; // Mark structural severing so poses re-sync at end of 2D
                    } else {
                        float sum_hp = 0.0f;
                        for (uint32_t k = 0; k < bp.count; ++k) {
                            if (b.is_segment_grown(k)) {
                                sum_hp += b.segment_hp[k];
                            }
                        }
                        b.total_hp = sum_hp;
                        pool_.hp[i] = std::clamp(sum_hp, 0.0f, pool_.max_hp[i]);
                    }
                }
            }

            // 3. Rock & CarryObject latches resolve per-entity in parallel; Host latches queue into compact list.
            const LatchType lt = pool_.latch_type[i];
            if (lt == LatchType::CarryObject) {
                const bool is_dead = (pool_.flags[i] & kEntityFlagPendingDeath) != 0U;
                const bool is_dormant = (pool_.flags[i] & kEntityFlagDormant) != 0U;
                const bool want_carry = clamp_finite(pool_.actuators[i].carry, 0.0f, 1.0f) > 0.40f;
                const uint8_t lcell = pool_.latch_local_cell[i];
                if (!is_dead && !is_dormant && pool_.stun_ticks[i] == 0U && want_carry &&
                    pool_.body[i].is_segment_grown(lcell) &&
                    pool_.blueprint[i].segments[lcell].type == OrganType::Grip &&
                    world_objects_.is_alive(pool_.carried_object_handle[i])) {
                    const uint32_t od = world_objects_.resolve_dense(pool_.carried_object_handle[i]);
                    if (od != WorldObjectHandle::kInvalidSlot) {
                        const float obj_mass = std::max(0.05f, world_objects_.biomass[od]);
                        const float mass_scale = pool_.mass[i] / (pool_.mass[i] + obj_mass * 1.35f);
                        pool_.force_x[i] *= mass_scale;
                        pool_.force_y[i] *= mass_scale;
                        pool_.force_z[i] *= mass_scale;
                        const float carry_damp = std::exp(-std::min(8.0f, obj_mass * 1.4f) * dt);
                        pool_.vx[i] *= carry_damp;
                        pool_.vy[i] *= carry_damp;
                        pool_.vz[i] *= carry_damp;
                    }
                }
            } else if (lt != LatchType::None) {
                const bool is_dead = (pool_.flags[i] & kEntityFlagPendingDeath) != 0U;
                const bool is_dormant = (pool_.flags[i] & kEntityFlagDormant) != 0U;
                const bool want_latch = clamp_finite(pool_.actuators[i].latch, 0.0f, 1.0f) > 0.5f;
                const uint8_t lcell = pool_.latch_local_cell[i];
                const bool dormant_breaks_latch = is_dormant && (lt == LatchType::Host);
                const bool grip_valid = !is_dead && !dormant_breaks_latch && want_latch &&
                                        pool_.body[i].is_segment_grown(lcell) &&
                                        pool_.blueprint[i].segments[lcell].type == OrganType::Grip;
                if (!grip_valid) {
                    pool_.latch_type[i] = LatchType::None;
                    pool_.latch_target[i] = kInvalidHandle;
                } else if (lt == LatchType::Rock) {
                    const Vec2 d_anc_xy = shortest_delta_vec(
                        {pool_.x[i], pool_.y[i]}, {pool_.latch_anchor_x[i], pool_.latch_anchor_y[i]},
                        world_w, world_h, topo
                    );
                    const Vec3 d_anc{d_anc_xy.x, d_anc_xy.y, pool_.latch_anchor_z[i] - pool_.z[i]};
                    if (d_anc.length() > 3.5f * pool_.radius[i]) {
                        pool_.latch_type[i] = LatchType::None;
                    } else {
                        const float anchor_damp = std::exp(-config_.rock_anchor_drag * dt);
                        pool_.vx[i] *= anchor_damp;
                        pool_.vy[i] *= anchor_damp;
                        pool_.vz[i] *= anchor_damp;
                        pool_.omega_yaw[i] *= anchor_damp;
                        pool_.omega_pitch[i] *= anchor_damp;
                        pool_.omega_roll[i] *= anchor_damp;
                        pool_.force_x[i] = d_anc.x * 24.0f * pool_.mass[i];
                        pool_.force_y[i] = d_anc.y * 24.0f * pool_.mass[i];
                        pool_.force_z[i] = d_anc.z * 24.0f * pool_.mass[i];
                        pool_.torque_yaw[i] *= 0.1f;
                        pool_.torque_pitch[i] *= 0.1f;
                        pool_.torque_roll[i] *= 0.1f;
                    }
                } else if (lt == LatchType::Host) {
                    const uint32_t slot = host_latch_cnt.fetch_add(1U, std::memory_order_relaxed);
                    active_host_latches_[slot] = i;
                }
            }
        }
        if (local_severed > 0ULL) {
            std::atomic_ref<uint64_t>(total_cells_severed_).fetch_add(local_severed, std::memory_order_relaxed);
        }
    });

    // Step 2C-Host: Resolve the tiny active Host-parasite siphon list (<1% of population, <0.02 ms, zero races).
    const uint32_t nhost = host_latch_cnt.load(std::memory_order_relaxed);
    for (uint32_t idx_l = 0; idx_l < nhost; ++idx_l) {
        const uint32_t i = active_host_latches_[idx_l];
        const uint8_t lcell = pool_.latch_local_cell[i];
        const uint32_t h = pool_.resolve_dense(pool_.latch_target[i]);
        const uint8_t hcell = pool_.latch_host_cell[i];
        if (h == EntityHandle::kInvalidSlot || h == i ||
            (pool_.flags[h] & kEntityFlagPendingDeath) != 0U ||
            !pool_.body[h].is_segment_grown(hcell)) {
            pool_.latch_type[i] = LatchType::None;
            pool_.latch_target[i] = kInvalidHandle;
            continue;
        }
        const Quat q_p = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
        const Quat q_h = Quat::from_euler_yxz(pool_.yaw[h], pool_.pitch[h], pool_.roll[h]);
        const Vec3 p_off = q_p.rotate_vec(pool_.body[i].poses[lcell].local_mid());
        const Vec3 h_off = q_h.rotate_vec(pool_.body[h].poses[hcell].local_mid());
        const Vec2 delta_xy = shortest_delta_vec(
            {pool_.x[i], pool_.y[i]}, {pool_.x[h], pool_.y[h]}, world_w, world_h, topo
        );
        const Vec3 gap{
            delta_xy.x + h_off.x - p_off.x,
            delta_xy.y + h_off.y - p_off.y,
            (pool_.z[h] - pool_.z[i]) + h_off.z - p_off.z
        };
        const float gap_d = gap.length();
        const float r_loc = segment_bounding_radius(pool_.blueprint[i].segments[lcell]);
        const float r_host = segment_bounding_radius(pool_.blueprint[h].segments[hcell]);
        const float max_tether = 4.5f * (r_loc + r_host) * 0.5f;
        if (gap_d > max_tether) {
            pool_.latch_type[i] = LatchType::None;
            pool_.latch_target[i] = kInvalidHandle;
            continue;
        }
        const float target_gap = r_loc + r_host;
        if (gap_d > target_gap && gap_d > 1e-4f) {
            const float pull = (gap_d - target_gap) * 36.0f;
            const float inv_g = 1.0f / gap_d;
            pool_.force_x[i] += gap.x * inv_g * pull * pool_.mass[i];
            pool_.force_y[i] += gap.y * inv_g * pull * pool_.mass[i];
            pool_.force_z[i] += gap.z * inv_g * pull * pool_.mass[i];
        }
        pool_.vx[i] = pool_.vx[i] * 0.25f + pool_.vx[h] * 0.75f;
        pool_.vy[i] = pool_.vy[i] * 0.25f + pool_.vy[h] * 0.75f;
        pool_.vz[i] = pool_.vz[i] * 0.25f + pool_.vz[h] * 0.75f;

        if (config_.enable_ecology) {
            const float siphoned_e = std::min(pool_.energy[h], config_.parasite_siphon_rate * dt);
            if (siphoned_e > 0.0f) {
                pool_.energy[h] -= siphoned_e;
                pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + siphoned_e * 0.90f);
            }
            const float host_spare_bio = std::max(0.0f, pool_.biomass[h] - 0.5f * pool_.body[h].living_biomass);
            const float para_room_bio = std::max(0.0f, pool_.body[i].max_biomass - pool_.biomass[i]);
            const float siphoned_bio = std::min({0.05f * dt, host_spare_bio, para_room_bio});
            if (siphoned_bio > 0.0f) {
                pool_.biomass[h] -= siphoned_bio;
                pool_.biomass[i] += siphoned_bio;
            }
        }
    }

    // Precompute per-cell living creature occupancy for canopy self-shading in parallel.
    const float core_base_upkeep = cell_spec(CellType::Core).basal_upkeep;
    const int grid_w = static_cast<int>(fields_.width());
    const int grid_h = static_cast<int>(fields_.height());
    const float tile_w = fields_.cell_width();
    const float tile_h = fields_.cell_height();
    const float inv_tile_w = 1.0f / tile_w;
    const float inv_tile_h = 1.0f / tile_h;
    const float inv_area_scale = 1.0f / fields_.cell_area_scale();

    const size_t fg_cells = static_cast<size_t>(fields_.cell_count());
    if (cell_occupancy_.size() != fg_cells) {
        cell_occupancy_.assign(fg_cells, 0U);
    } else if (fg_cells >= 16384U) {
        thread_pool_.parallel_for(0, fg_cells, 8192U, [&](size_t b0, size_t b1) {
            std::fill(cell_occupancy_.begin() + static_cast<ptrdiff_t>(b0),
                      cell_occupancy_.begin() + static_cast<ptrdiff_t>(b1),
                      0U);
        });
    } else {
        std::fill(cell_occupancy_.begin(), cell_occupancy_.end(), 0U);
    }
    if (config_.enable_ecology && fg_cells > 0U) {
        thread_pool_.parallel_for(0, count, 256, [&](size_t b0, size_t b1) {
            for (size_t iu = b0; iu < b1; ++iu) {
                const uint32_t i = static_cast<uint32_t>(iu);
                if ((pool_.flags[i] & (kEntityFlagPendingDeath | kEntityFlagSpore)) != 0U) {
                    continue;
                }
                int cgx = 0, cgy = 0;
                fields_.world_to_grid(pool_.x[i], pool_.y[i], cgx, cgy);
                const size_t cidx = static_cast<size_t>(cgy) * static_cast<size_t>(grid_w) + static_cast<size_t>(cgx);
                std::atomic_ref<uint16_t> ref(cell_occupancy_[cidx]);
                uint16_t cur = ref.load(std::memory_order_relaxed);
                while (cur < 65535U && !ref.compare_exchange_weak(cur, static_cast<uint16_t>(cur + 1U), std::memory_order_relaxed)) {}
            }
        });
    }

    auto eval_body_rock = [&](
        float px, float py, float cos_a, float sin_a,
        const BodyBlueprint& bp_ref, const BodyState& b_ref,
        bool skip_rocks,
        float& out_push_x, float& out_push_y,
        int& out_center_hits, float& out_max_pen
    ) noexcept {
        out_push_x = 0.0f;
        out_push_y = 0.0f;
        out_center_hits = 0;
        out_max_pen = 0.0f;
        float max_pos_x = 0.0f;
        float min_neg_x = 0.0f;
        float max_pos_y = 0.0f;
        float min_neg_y = 0.0f;

        for (uint32_t k = 0; k < bp_ref.count; ++k) {
            if (!b_ref.is_segment_grown(k)) {
                continue;
            }
            const float cr = (bp_ref.count == 1U) ? b_ref.bounding_radius : segment_bounding_radius(bp_ref.segments[k]);
            const float cr_sq = cr * cr;
            const Vec3 lm = b_ref.poses[k].local_mid();
            const Vec2 off = local_to_world_offset(lm.x, lm.y, cos_a, sin_a);
            const float cx = px + off.x;
            const float cy = py + off.y;

            if ((!skip_rocks && fields_.is_rock_at(cx, cy)) ||
                (bounded && (cx < 0.0f || cx >= world_w || cy < 0.0f || cy >= world_h))) {
                ++out_center_hits;
            }

            const int gx0 = static_cast<int>(std::floor((cx - cr) * inv_tile_w));
            const int gx1 = static_cast<int>(std::floor((cx + cr) * inv_tile_w));
            const int gy0 = static_cast<int>(std::floor((cy - cr) * inv_tile_h));
            const int gy1 = static_cast<int>(std::floor((cy + cr) * inv_tile_h));

            float cell_best_pen = 0.0f;
            float cell_px = 0.0f;
            float cell_py = 0.0f;

            for (int ty = gy0; ty <= gy1; ++ty) {
                for (int tx = gx0; tx <= gx1; ++tx) {
                    const bool out_wall = bounded && (tx < 0 || tx >= grid_w || ty < 0 || ty >= grid_h);
                    if (!out_wall && (skip_rocks || !fields_.is_rock_cell(tx, ty))) {
                        continue;
                    }
                    const float rx0 = static_cast<float>(tx) * tile_w;
                    const float rx1 = rx0 + tile_w;
                    const float ry0 = static_cast<float>(ty) * tile_h;
                    const float ry1 = ry0 + tile_h;

                    const float qx = std::clamp(cx, rx0, rx1);
                    const float qy = std::clamp(cy, ry0, ry1);
                    const float ddx = cx - qx;
                    const float ddy = cy - qy;
                    const float d2 = ddx * ddx + ddy * ddy;
                    if (d2 >= cr_sq) {
                        continue;
                    }

                    float tnx = 0.0f;
                    float tny = 0.0f;
                    float pen = 0.0f;
                    if (d2 > 1e-8f) {
                        const float dist = std::sqrt(d2);
                        tnx = ddx / dist;
                        tny = ddy / dist;
                        pen = cr - dist;
                    } else {
                        const float dl = cx - rx0;
                        const float dr = rx1 - cx;
                        const float db = cy - ry0;
                        const float dt_f = ry1 - cy;
                        float min_fd = dl;
                        tnx = -1.0f;
                        tny = 0.0f;
                        if (dr < min_fd) { min_fd = dr; tnx = 1.0f; tny = 0.0f; }
                        if (db < min_fd) { min_fd = db; tnx = 0.0f; tny = -1.0f; }
                        if (dt_f < min_fd) { min_fd = dt_f; tnx = 0.0f; tny = 1.0f; }
                        pen = cr + min_fd;
                    }

                    if (pen > cell_best_pen) {
                        cell_best_pen = pen;
                        cell_px = tnx * pen;
                        cell_py = tny * pen;
                    }
                }
            }

            if (cell_best_pen > 0.0f) {
                if (cell_best_pen > out_max_pen) {
                    out_max_pen = cell_best_pen;
                }
                if (cell_px > max_pos_x) max_pos_x = cell_px;
                if (cell_px < min_neg_x) min_neg_x = cell_px;
                if (cell_py > max_pos_y) max_pos_y = cell_py;
                if (cell_py < min_neg_y) min_neg_y = cell_py;
            }
        }

        out_push_x = max_pos_x + min_neg_x;
        out_push_y = max_pos_y + min_neg_y;
    };

    // Step 2D: Parallel 3D integration, rock/terrain collision, physiology, atomic ecology, growth & spores.
    std::atomic<uint32_t> juv_cnt{0U};
    const uint32_t eff_p_stride = std::max(1U, config_.perception_stride_ticks);

    thread_pool_.parallel_for_indexed(0, count, 64, [&](uint32_t slot_idx, size_t beg, size_t end) {
        const uint32_t wslot = std::min(slot_idx, static_cast<uint32_t>(tls_pending_births_.size() - 1U));
        uint64_t local_grown = 0ULL;

        auto try_reserve_birth = [&]() noexcept -> bool {
            uint32_t cur = reserved_pop.load(std::memory_order_relaxed);
            while (cur < pool_.capacity()) {
                if (reserved_pop.compare_exchange_weak(cur, cur + 1U, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    return true;
                }
            }
            return false;
        };

        for (size_t iu = beg; iu < end; ++iu) {
            const uint32_t i = static_cast<uint32_t>(iu);
            if ((pool_.flags[i] & kEntityFlagPendingDeath) != 0U) {
                continue;
            }

            ++pool_.age_ticks[i];
            if (pool_.spore_cooldown[i] > 0U) {
                --pool_.spore_cooldown[i];
            }
            if (mated_this_tick_[i] == 0U && pool_.repro_cooldown[i] > 0U) {
                --pool_.repro_cooldown[i];
            }
            if (pool_.stun_ticks[i] > 0U) {
                --pool_.stun_ticks[i];
            }
            if (pool_.web_ticks[i] > 0U) {
                --pool_.web_ticks[i];
            }
            if (pool_.vocal_cooldown[i] > 0U) {
                --pool_.vocal_cooldown[i];
            }
            if (pool_.launch_cooldown[i] > 0U) {
                --pool_.launch_cooldown[i];
            }
            if (pool_.shock_cooldown[i] > 0U) {
                --pool_.shock_cooldown[i];
            }

            const BodyBlueprint& bp = pool_.blueprint[i];
            BodyState& b = pool_.body[i];
            const float inv_m = pool_.inv_mass[i];
            const Vec3 inv_i3 = pool_.inv_inertia_3d[i];
            const float core_r = std::max(0.5f, segment_bounding_radius(bp.segments[0]));
            const float core_rz = pool_.core_rz_cached[i];
            const float water_blend_pre = compute_water_blend(pool_.z[i], sea_z, core_r);
            const float water_drag_scale = config_.water_drag / 1.6f;
            const float terr_z_pre = fields_.sample_height(pool_.x[i], pool_.y[i]);
            const bool grounded_pre = (pool_.limb_contact_frac[i] > 0.01f) || (pool_.z[i] <= terr_z_pre + core_rz + 0.85f);

            const bool is_webbed = (pool_.web_ticks[i] > 0U);
            const float web_drag_mult = is_webbed ? 4.0f : 1.0f;
            const float web_sticky_add = is_webbed ? 3.5f : 0.0f;
            const float base_xy_drag = pool_.drag[i] * (0.45f + 0.55f * water_blend_pre * water_drag_scale);
            const float land_fric_drag = (grounded_pre && water_blend_pre < 0.5f)
                ? (0.30f * config_.ground_friction * (1.0f - water_blend_pre) * (1.0f - 0.65f * pool_.limb_contact_frac[i]))
                : 0.0f;
            const float xy_drag_factor = std::exp(-((base_xy_drag + land_fric_drag) * web_drag_mult + web_sticky_add) * dt);
            const float z_drag_factor = std::exp(-(pool_.drag[i] * (0.35f + 0.85f * water_blend_pre * water_drag_scale) * web_drag_mult + web_sticky_add) * dt);

            float vx = (pool_.vx[i] + pool_.force_x[i] * inv_m * dt) * xy_drag_factor;
            float vy = (pool_.vy[i] + pool_.force_y[i] * inv_m * dt) * xy_drag_factor;
            float vz = (pool_.vz[i] + pool_.force_z[i] * inv_m * dt) * z_drag_factor;
            float omega = (pool_.omega_yaw[i] + pool_.torque_yaw[i] * inv_i3.z * dt) * ang_drag_factor;
            float omega_p = (pool_.omega_pitch[i] + pool_.torque_pitch[i] * inv_i3.y * dt) * ang_drag_factor;
            float omega_r = (pool_.omega_roll[i] + pool_.torque_roll[i] * inv_i3.x * dt) * ang_drag_factor;

            const float speed_sq = vx * vx + vy * vy + vz * vz;
            if (speed_sq > max_speed_sq && speed_sq > 0.0f) {
                const float s = max_speed / std::sqrt(speed_sq);
                vx *= s;
                vy *= s;
                vz *= s;
            }
            omega = std::clamp(omega, -max_omega, max_omega);
            omega_p = std::clamp(omega_p, -max_omega, max_omega);
            omega_r = std::clamp(omega_r, -max_omega, max_omega);

            const float old_x = pool_.x[i];
            const float old_y = pool_.y[i];
            const float old_angle = pool_.yaw[i];
            float nx = old_x + vx * dt;
            float ny = old_y + vy * dt;
            float nz = pool_.z[i] + vz * dt;
            float new_angle = wrap_angle(old_angle + omega * dt);
            const float new_pitch = std::clamp(pool_.pitch[i] + omega_p * dt, -1.25f, 1.25f);
            const float new_roll = std::clamp(pool_.roll[i] + omega_r * dt, -1.25f, 1.25f);

            if (bounded) {
                const float r = std::min(pool_.radius[i], 0.45f * std::min(world_w, world_h));
                if (pool_.latch_type[i] != LatchType::Rock) {
                    const float soft_m = std::min(r * 1.6f, 0.25f * std::min(world_w, world_h));
                    if (nx < soft_m) vx += (soft_m - nx) * 4.0f * dt;
                    else if (nx > world_w - soft_m) vx -= (nx - (world_w - soft_m)) * 4.0f * dt;
                    if (ny < soft_m) vy += (soft_m - ny) * 4.0f * dt;
                    else if (ny > world_h - soft_m) vy -= (ny - (world_h - soft_m)) * 4.0f * dt;
                }
                if (nx < r) {
                    nx = r;
                    if (vx < 0.0f) vx = -vx * 0.5f;
                    pool_.touched_rock[i] = 1U;
                } else if (nx > world_w - r) {
                    nx = world_w - r;
                    if (vx > 0.0f) vx = -vx * 0.5f;
                    pool_.touched_rock[i] = 1U;
                }
                if (ny < r) {
                    ny = r;
                    if (vy < 0.0f) vy = -vy * 0.5f;
                    pool_.touched_rock[i] = 1U;
                } else if (ny > world_h - r) {
                    ny = world_h - r;
                    if (vy > 0.0f) vy = -vy * 0.5f;
                    pool_.touched_rock[i] = 1U;
                }
                nx = clamp_coord(nx, world_w);
                ny = clamp_coord(ny, world_h);
            } else {
                nx = wrap_coord(nx, world_w);
                ny = wrap_coord(ny, world_h);
            }

            const bool overflying_rock = (nz - core_rz) > (fields_.sample_height(nx, ny) + kRockBarrierHeight);
            if (!overflying_rock && fields_.is_rock_at(nx, ny)) {
                pool_.touched_rock[i] = 1U;
                const bool can_slide_x = !fields_.is_rock_at(nx, old_y);
                const bool can_slide_y = !fields_.is_rock_at(old_x, ny);
                if (can_slide_x && !can_slide_y) {
                    ny = old_y;
                    vy = -vy * 0.4f;
                } else if (can_slide_y && !can_slide_x) {
                    nx = old_x;
                    vx = -vx * 0.4f;
                } else {
                    nx = old_x;
                    ny = old_y;
                    vx = -vx * 0.4f;
                    vy = -vy * 0.4f;
                }
            }

            float cos_na = std::cos(new_angle);
            float sin_na = std::sin(new_angle);

            if (b.grown_count > 1U) {
                const float br = b.bounding_radius;
                const int bgx0 = static_cast<int>(std::floor((nx - br) * inv_tile_w));
                const int bgx1 = static_cast<int>(std::floor((nx + br) * inv_tile_w));
                const int bgy0 = static_cast<int>(std::floor((ny - br) * inv_tile_h));
                const int bgy1 = static_cast<int>(std::floor((ny + br) * inv_tile_h));
                bool near_any_solid = bounded && (bgx0 < 0 || bgx1 >= grid_w || bgy0 < 0 || bgy1 >= grid_h);
                if (!near_any_solid && !overflying_rock) {
                    for (int ty = bgy0; ty <= bgy1 && !near_any_solid; ++ty) {
                        for (int tx = bgx0; tx <= bgx1; ++tx) {
                            if (fields_.is_rock_cell(tx, ty)) {
                                near_any_solid = true;
                                break;
                            }
                        }
                    }
                }

                if (near_any_solid) {
                    float push_x = 0.0f;
                    float push_y = 0.0f;
                    int center_hits = 0;
                    float max_pen = 0.0f;
                    bool had_overlap = false;

                    for (int iter = 0; iter < 2; ++iter) {
                        eval_body_rock(nx, ny, cos_na, sin_na, bp, b, overflying_rock, push_x, push_y, center_hits, max_pen);
                        if (max_pen <= 1e-4f) {
                            break;
                        }
                        had_overlap = true;
                        pool_.touched_rock[i] = 1U;
                        const float plen_sq = push_x * push_x + push_y * push_y;
                        if (plen_sq > 1e-8f) {
                            const float cand_x = apply_topology_coord(nx + push_x, world_w, topo);
                            const float cand_y = apply_topology_coord(ny + push_y, world_h, topo);
                            if (overflying_rock || !fields_.is_rock_at(cand_x, cand_y)) {
                                nx = cand_x;
                                ny = cand_y;
                            }
                            const float plen = std::sqrt(plen_sq);
                            const float pnx = push_x / plen;
                            const float pny = push_y / plen;
                            const float vn = vx * pnx + vy * pny;
                            if (vn < 0.0f) {
                                vx -= 1.3f * vn * pnx;
                                vy -= 1.3f * vn * pny;
                            }
                        } else {
                            break;
                        }
                    }

                    if (had_overlap) {
                        eval_body_rock(nx, ny, cos_na, sin_na, bp, b, overflying_rock, push_x, push_y, center_hits, max_pen);
                        if (center_hits > 0) {
                            pool_.touched_rock[i] = 1U;
                            const float cos_oa = std::cos(old_angle);
                            const float sin_oa = std::sin(old_angle);

                            float op_x = 0.0f, op_y = 0.0f, op_pen = 0.0f;
                            int old_hits = 0;
                            eval_body_rock(old_x, old_y, cos_oa, sin_oa, bp, b, overflying_rock, op_x, op_y, old_hits, op_pen);

                            bool resolved = false;
                            if (std::abs(wrap_angle(new_angle - old_angle)) > 1e-5f) {
                                float tpx = 0.0f, tpy = 0.0f, tpen = 0.0f;
                                int thits = 0;
                                eval_body_rock(nx, ny, cos_oa, sin_oa, bp, b, overflying_rock, tpx, tpy, thits, tpen);
                                if (thits < center_hits) {
                                    new_angle = old_angle;
                                    cos_na = cos_oa;
                                    sin_na = sin_oa;
                                    omega *= -0.3f;
                                    center_hits = thits;
                                    resolved = (thits == 0);
                                }
                            }
                            if (!resolved) {
                                float tpx = 0.0f, tpy = 0.0f, tpen = 0.0f;
                                int thits = 0;
                                eval_body_rock(old_x, old_y, cos_na, sin_na, bp, b, overflying_rock, tpx, tpy, thits, tpen);
                                if (thits < center_hits) {
                                    nx = old_x;
                                    ny = old_y;
                                    vx *= -0.35f;
                                    vy *= -0.35f;
                                    center_hits = thits;
                                    resolved = (thits == 0);
                                }
                            }
                            if (!resolved && old_hits < center_hits) {
                                nx = old_x;
                                ny = old_y;
                                new_angle = old_angle;
                                cos_na = cos_oa;
                                sin_na = sin_oa;
                                vx *= -0.35f;
                                vy *= -0.35f;
                                omega *= -0.3f;
                            }
                        }
                    }
                }
            }

            if (!overflying_rock && fields_.is_rock_at(nx, ny)) {
                nx = old_x;
                ny = old_y;
                vx *= -0.3f;
                vy *= -0.3f;
            }

            const float terr_z_now = fields_.sample_height(nx, ny);
            const float core_min_z = terr_z_now + core_rz;
            const float max_world_z = std::max(sea_z, terr_z_now) + std::max(64.0f, 0.75f * config_.terrain_height_scale);
            if (nz < core_min_z) {
                nz = core_min_z;
                const Vec3 n_t = fields_.sample_normal(nx, ny);
                const float sl_t = fields_.sample_slope(nx, ny);
                const float mu_s = EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Grip) ? 0.85f : 0.42f;
                if (sl_t <= mu_s * std::max(0.05f, n_t.z)) {
                    if (vz < 0.0f) {
                        vz = 0.0f;
                    }
                } else {
                    const float vn_t = vx * n_t.x + vy * n_t.y + vz * n_t.z;
                    if (vn_t < 0.0f) {
                        vx -= n_t.x * vn_t * 1.05f;
                        vy -= n_t.y * vn_t * 1.05f;
                        vz -= n_t.z * vn_t * 1.05f;
                    }
                }
            } else if (nz > max_world_z) {
                nz = max_world_z;
                if (vz > 0.0f) {
                    vz = 0.0f;
                }
            }

            const Quat q_new = Quat::from_euler_yxz(new_angle, new_pitch, new_roll);

            const bool is_spore = (pool_.flags[i] & kEntityFlagSpore) != 0U;
            const bool dormant = (pool_.flags[i] & kEntityFlagDormant) != 0U;
            const bool want_latch = clamp_finite(pool_.actuators[i].latch, 0.0f, 1.0f) > 0.5f;
            if (!is_spore && !dormant && want_latch &&
                pool_.latch_type[i] == LatchType::None &&
                EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Grip)) {
                for (uint32_t k = 0; k < bp.count; ++k) {
                    if (!b.is_segment_grown(k) || bp.segments[k].type != OrganType::Grip) {
                        continue;
                    }
                    const float seg_r = segment_bounding_radius(bp.segments[k]);
                    const float probe_r = std::max(2.0f, seg_r) * 2.2f;
                    const Vec3 off = q_new.rotate_vec(b.poses[k].local_mid());
                    const Vec3 tip_off = q_new.rotate_vec(b.poses[k].local_tip);
                    const float cx = nx + off.x;
                    const float cy = ny + off.y;
                    const Vec3 gdir = (q_new * b.poses[k].local_orient).forward();
                    bool near_rock = fields_.is_rock_at(cx + gdir.x * probe_r, cy + gdir.y * probe_r) ||
                                     fields_.is_rock_at(cx + probe_r, cy) ||
                                     fields_.is_rock_at(cx - probe_r, cy) ||
                                     fields_.is_rock_at(cx, cy + probe_r) ||
                                     fields_.is_rock_at(cx, cy - probe_r);
                    if (!near_rock && bounded &&
                        (cx < probe_r || cx > world_w - probe_r ||
                         cy < probe_r || cy > world_h - probe_r)) {
                        near_rock = true;
                    }
                    if (!near_rock) {
                        const float tip_x = nx + tip_off.x;
                        const float tip_y = ny + tip_off.y;
                        const float tip_z = nz + tip_off.z;
                        const float tip_tz = fields_.sample_height(tip_x, tip_y);
                        const bool touching_substrate = (tip_z <= tip_tz + seg_r + 1.5f);
                        const bool steep_cliff = fields_.sample_slope(tip_x, tip_y) >= 0.38f;
                        const bool ventral_holdfast = (gdir.z < -0.35f) && (fields_.sample_effective_water_depth(tip_x, tip_y) > 0.5f);
                        if (touching_substrate && (steep_cliff || ventral_holdfast)) {
                            near_rock = true;
                        }
                    }
                    if (near_rock) {
                        pool_.latch_type[i] = LatchType::Rock;
                        pool_.latch_local_cell[i] = static_cast<uint8_t>(k);
                        pool_.latch_anchor_x[i] = nx;
                        pool_.latch_anchor_y[i] = ny;
                        pool_.latch_anchor_z[i] = nz;
                        break;
                    }
                }
            }

            pool_.x[i] = nx;
            pool_.y[i] = ny;
            pool_.z[i] = nz;
            pool_.vx[i] = vx;
            pool_.vy[i] = vy;
            pool_.vz[i] = vz;
            pool_.omega_yaw[i] = omega;
            pool_.omega_pitch[i] = omega_p;
            pool_.omega_roll[i] = omega_r;
            pool_.yaw[i] = new_angle;
            pool_.pitch[i] = new_pitch;
            pool_.roll[i] = new_roll;
            pool_.gait_phase[i] = next_gait_phase_[i];

            const ActuatorState& act = pool_.actuators[i];
            const PhysiologyTraits& tr = pool_.traits[i];

            if (is_spore || dormant) {
                pool_.color_r[i] = tr.base_r;
                pool_.color_g[i] = tr.base_g;
                pool_.color_b[i] = tr.base_b;
            } else {
                const float sr = clamp_finite(act.color_shift_r, -1.0f, 1.0f);
                const float sg = clamp_finite(act.color_shift_g, -1.0f, 1.0f);
                const float sb = clamp_finite(act.color_shift_b, -1.0f, 1.0f);
                const float gl = clamp_finite(act.color_glow, 0.0f, 1.0f);
                pool_.color_r[i] = std::clamp(tr.base_r + 0.45f * sr + 0.35f * gl, 0.0f, 1.0f);
                pool_.color_g[i] = std::clamp(tr.base_g + 0.45f * sg + 0.35f * gl, 0.0f, 1.0f);
                pool_.color_b[i] = std::clamp(tr.base_b + 0.45f * sb + 0.35f * gl, 0.0f, 1.0f);
            }

            if (!is_spore && !dormant &&
                EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::PheromoneGland)) {
                for (uint32_t k = 0; k < bp.count; ++k) {
                    if (!b.is_segment_grown(k) || bp.segments[k].type != OrganType::PheromoneGland) {
                        continue;
                    }
                    const uint32_t ch = static_cast<uint32_t>(bp.segments[k].param % 3U);
                    const float req = clamp_finite(act.pheromone_emit[ch], 0.0f, 1.0f);
                    if (req > 0.01f) {
                        const float emit_amt = req * 15.0f * dt;
                        const float cost = req * config_.pheromone_emit_cost * dt;
                        if (!config_.enable_ecology || pool_.energy[i] > cost + 0.25f) {
                            const Vec3 off = q_new.rotate_vec(b.poses[k].local_mid());
                            fields_.atomic_emit_pheromone(ch, nx + off.x, ny + off.y, emit_amt);
                            if (config_.enable_ecology) {
                                pool_.energy[i] -= cost;
                            }
                        }
                    }
                }
            }

            bool pose_local_dirty = (body_dirty_[i] == 2U);
            float water_blend_now = water_blend_pre;

            if (config_.enable_ecology) {
                if (is_spore) {
                    pool_.energy[i] -= 0.10f * config_.basal_energy_burn * dt;
                    if (pool_.age_ticks[i] >= config_.spore_min_drift_ticks) {
                        const bool favorable_food = (pool_.sensed_sunlight[i] >= 0.20f) ||
                                                    (pool_.sensed_plant[i] >= 0.15f) ||
                                                    (pool_.sensed_nutrient[i] >= 0.30f);
                        const bool favorable_temp = std::abs(pool_.sensed_temperature[i] - tr.temp_preference) <= 18.0f;
                        if ((favorable_food && favorable_temp) || pool_.age_ticks[i] >= config_.spore_max_drift_ticks) {
                            pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] & ~kEntityFlagSpore);
                            pose_local_dirty = true;
                        }
                    }
                } else {
                    const float raw_upkeep_ratio = std::max(0.1f, b.total_upkeep / core_base_upkeep);
                    const float upkeep_scale = std::pow(raw_upkeep_ratio, 0.75f);
                    float basal = config_.basal_energy_burn * upkeep_scale;
                    if (dormant) {
                        basal *= config_.dormancy_upkeep_scale;
                    }
                    const float shelter_here = pool_.sensed_shelter[i];
                    const float excess_temp = std::max(0.0f, std::abs(pool_.sensed_temperature[i] - tr.temp_preference) - 8.0f) *
                                              (1.0f - 0.50f * shelter_here);
                    const float temp_burn = excess_temp * config_.temp_penalty_rate * (dormant ? 0.25f : 1.0f);

                    float color_burn = 0.0f;
                    if (!dormant) {
                        const float c_effort =
                            (std::abs(clamp_finite(act.color_shift_r, -1.0f, 1.0f)) +
                             std::abs(clamp_finite(act.color_shift_g, -1.0f, 1.0f)) +
                             std::abs(clamp_finite(act.color_shift_b, -1.0f, 1.0f))) * (1.0f / 3.0f) +
                            clamp_finite(act.color_glow, 0.0f, 1.0f);
                        color_burn = c_effort * config_.color_mod_energy_cost;
                    }

                    pool_.energy[i] -= (basal + temp_burn + color_burn + pool_.muscle_energy_burn[i]) * dt;

                    water_blend_now = compute_water_blend(nz, sea_z, core_r);
                    const bool has_photo = EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Photosynthesizer);
                    const float photo_o2 = has_photo ? (0.35f * pool_.sensed_sunlight[i]) : 0.0f;
                    const float breath_cap =
                        (1.0f - tr.aquatic_terrestrial) * water_blend_now +
                        tr.aquatic_terrestrial * (1.0f - water_blend_now) +
                        photo_o2;
                    constexpr float kBreathThreshold = 0.30f;
                    if (breath_cap >= kBreathThreshold) {
                        const float o2_rec = (breath_cap - kBreathThreshold) * 0.45f;
                        pool_.oxygen[i] = std::min(1.0f, pool_.oxygen[i] + o2_rec * dt);
                    } else if (config_.oxygen_drain_rate > 0.0f) {
                        const float deficit = (kBreathThreshold - breath_cap) / kBreathThreshold;
                        const float dorm_mod = dormant ? 0.35f : 1.0f;
                        pool_.oxygen[i] = std::max(0.0f, pool_.oxygen[i] - config_.oxygen_drain_rate * deficit * dorm_mod * dt);
                    }
                    if (pool_.oxygen[i] <= 0.05f) {
                        const float hypox = (0.05f - pool_.oxygen[i]) / 0.05f;
                        b.segment_hp[0] = std::max(0.0f, b.segment_hp[0] - 1.8f * hypox * dt);
                        pool_.energy[i] -= 0.8f * hypox * dt;
                    }

                    const float moist_here = fields_.sample_moisture(nx, ny);
                    const BiomeType biome_here = fields_.sample_biome(nx, ny);
                    const LocalWeatherSample lw_here = fields_.sample_weather(nx, ny);
                    const float liquid_rain = lw_here.precip * (1.0f - 0.65f * lw_here.snow_frac);
                    if (water_blend_now > 0.25f || moist_here > 0.68f || liquid_rain > 0.10f) {
                        const float rain_rehyd = 0.24f * liquid_rain * (1.0f - 0.45f * shelter_here);
                        const float rehyd = 0.28f * water_blend_now + 0.14f * std::max(0.0f, moist_here - 0.55f) + rain_rehyd;
                        pool_.hydration[i] = std::min(1.0f, pool_.hydration[i] + rehyd * dt);
                    } else if (config_.desiccation_rate > 0.0f) {
                        const float biome_dry = (biome_here == BiomeType::Desert)
                            ? 0.22f
                            : ((biome_here == BiomeType::Savanna || biome_here == BiomeType::Volcanic) ? 0.12f : 0.0f);
                        const float dryness = std::max(0.0f, 0.58f - moist_here) + biome_dry + 0.30f * lw_here.drought;
                        const float heat = std::clamp((pool_.sensed_temperature[i] - 20.0f) / 22.0f, 0.0f, 1.5f);
                        const float skin_vuln = 1.0f - 0.72f * tr.aquatic_terrestrial;
                        const float dorm_mod = dormant ? 0.30f : 1.0f;
                        const float des_rate = config_.desiccation_rate *
                            (dryness * (2.0f + 1.1f * heat)) * skin_vuln * dorm_mod * (1.0f - 0.55f * shelter_here);
                        pool_.hydration[i] = std::max(0.0f, pool_.hydration[i] - des_rate * dt);
                    }
                    if (pool_.hydration[i] < 0.20f) {
                        const float dry_stress = (0.20f - pool_.hydration[i]) / 0.20f;
                        pool_.energy[i] -= 0.45f * dry_stress * dt;
                        if (pool_.hydration[i] <= 0.02f) {
                            b.segment_hp[0] = std::max(0.0f, b.segment_hp[0] - 0.85f * dt);
                        }
                    }

                    if (pool_.toxin_load[i] > 0.0f) {
                        const float res = tr.toxin_resistance;
                        const float hp_dmg = pool_.toxin_load[i] * config_.toxin_hp_damage_rate * (1.0f - 0.75f * res) * dt;
                        const float e_drain = pool_.toxin_load[i] * config_.toxin_energy_drain_rate * (1.0f - 0.50f * res) * dt;
                        b.segment_hp[0] = std::max(0.0f, b.segment_hp[0] - hp_dmg);
                        pool_.energy[i] -= e_drain;
                        pool_.toxin_load[i] *= std::exp(-(config_.toxin_decay_rate + 0.6f * res) * dt);
                        if (pool_.toxin_load[i] < 1e-4f) {
                            pool_.toxin_load[i] = 0.0f;
                        }
                    }

                    if (has_photo) {
                        const float dorm_scale = dormant ? 0.20f : 1.0f;
                        const float photo_diet_eff = 1.0f - 0.75f * tr.diet;
                        for (uint32_t k = 0; k < bp.count; ++k) {
                            if (!b.is_segment_grown(k) || bp.segments[k].type != OrganType::Photosynthesizer) {
                                continue;
                            }
                            const Vec3 off = q_new.rotate_vec(b.poses[k].local_mid());
                            const float px_seg = nx + off.x;
                            const float py_seg = ny + off.y;
                            const float cell_sun = fields_.sample_sunlight(px_seg, py_seg);
                            int sgx = 0, sgy = 0;
                            fields_.world_to_grid(px_seg, py_seg, sgx, sgy);
                            uint32_t occ_3x3 = 0U;
                            if (!cell_occupancy_.empty()) {
                                for (int dy = -1; dy <= 1; ++dy) {
                                    const int ny_g = sgy + dy;
                                    if (bounded && (ny_g < 0 || ny_g >= grid_h)) continue;
                                    const int wy_g = bounded ? ny_g : ((ny_g % grid_h + grid_h) % grid_h);
                                    const size_t row_off = static_cast<size_t>(wy_g) * static_cast<size_t>(grid_w);
                                    for (int dx = -1; dx <= 1; ++dx) {
                                        const int nx_g = sgx + dx;
                                        if (bounded && (nx_g < 0 || nx_g >= grid_w)) continue;
                                        const int wx_g = bounded ? nx_g : ((nx_g % grid_w + grid_w) % grid_w);
                                        occ_3x3 += cell_occupancy_[row_off + static_cast<size_t>(wx_g)];
                                    }
                                }
                            }
                            const float crowd_density = static_cast<float>(occ_3x3) * inv_area_scale;
                            const float plant_density = fields_.sample_plant(px_seg, py_seg) * inv_area_scale;
                            const float nutr_density = fields_.sample_nutrient(px_seg, py_seg) * inv_area_scale;
                            const float canopy_shade = 1.0f / (
                                1.0f + 0.65f * std::max(0.0f, crowd_density - 1.0f) + 0.35f * plant_density
                            );
                            const float nutr_boost = 0.25f + 0.75f * (nutr_density / (nutr_density + 0.25f));
                            const float eff_sun = cell_sun * canopy_shade * nutr_boost * photo_diet_eff;
                            pool_.energy[i] = std::min(
                                pool_.max_energy[i],
                                pool_.energy[i] + eff_sun * config_.photosynthesis_rate * dorm_scale * dt
                            );
                            if (!dormant && cell_sun > 0.05f && pool_.biomass[i] < b.max_biomass) {
                                const float room_bio = b.max_biomass - pool_.biomass[i];
                                if (room_bio > 1e-6f) {
                                    const float uptake = fields_.atomic_consume_nutrient(
                                        px_seg, py_seg, std::min(room_bio, 0.06f * eff_sun * dt)
                                    );
                                    pool_.biomass[i] += uptake;
                                }
                            }
                        }
                    }

                    const float ingest_cmd = clamp_finite(act.ingest, 0.0f, 1.0f);
                    const bool has_mouth = EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Mouth);
                    if (!dormant && has_mouth && ingest_cmd > 0.05f) {
                        const float herb_eff = 1.0f - 0.80f * tr.diet;
                        const float scav_eff = 0.20f + 0.80f * tr.diet;
                        const float herb_intake = 0.20f + 0.80f * herb_eff;
                        const float scav_intake = 0.20f + 0.80f * scav_eff;
                        for (uint32_t k = 0; k < bp.count; ++k) {
                            if (!b.is_segment_grown(k) || bp.segments[k].type != OrganType::Mouth) {
                                continue;
                            }
                            if (pool_.energy[i] >= pool_.max_energy[i] && pool_.biomass[i] >= b.max_biomass) {
                                break;
                            }
                            const Vec3 off = q_new.rotate_vec(b.poses[k].local_mid());
                            const float mx = nx + off.x;
                            const float my = ny + off.y;

                            const float eaten_p = fields_.atomic_graze_plant(mx, my, config_.graze_rate * ingest_cmd * herb_intake * dt);
                            const float eaten_d = fields_.atomic_consume_detritus(mx, my, config_.graze_rate * ingest_cmd * scav_intake * dt);
                            const float total_eaten = eaten_p + eaten_d;
                            if (total_eaten > 0.0f) {
                                const float gained_e = eaten_p * config_.energy_per_plant * herb_eff +
                                                       eaten_d * config_.energy_per_detritus * scav_eff;
                                pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + gained_e);
                                const float assimilated = total_eaten * 0.45f;
                                const float respired = total_eaten - assimilated;
                                pool_.biomass[i] += assimilated;
                                if (respired > 0.0f) {
                                    (void)fields_.atomic_deposit_nutrient(mx, my, respired);
                                }
                            }
                        }

                        if (config_.enable_micro_fauna &&
                            (pool_.energy[i] < pool_.max_energy[i] || pool_.biomass[i] < b.max_biomass)) {
                            const uint32_t midx = pool_.nearest_micro_idx[i];
                            if (midx < micro_pool_.count() &&
                                std::atomic_ref<const uint8_t>(micro_pool_.eaten_flag[midx]).load(std::memory_order_relaxed) == 0U) {
                                const float mdx = shortest_delta(nx, micro_pool_.x[midx], world_w, topo);
                                const float mdy = shortest_delta(ny, micro_pool_.y[midx], world_h, topo);
                                const float mdz = micro_pool_.z[midx] - nz;
                                const float catch_r = pool_.radius[i] + 5.0f;
                                if (mdx * mdx + mdy * mdy + mdz * mdz <= catch_r * catch_r) {
                                    const float mbio = micro_pool_.claim_eaten(midx);
                                    if (mbio > 0.0f) {
                                        const float diet_match = 0.45f + 0.55f * tr.diet;
                                        pool_.energy[i] = std::min(
                                            pool_.max_energy[i],
                                            pool_.energy[i] + mbio * config_.micro_eat_energy_scale * diet_match
                                        );
                                        const float assimilated = mbio * 0.45f;
                                        const float respired = mbio - assimilated;
                                        pool_.biomass[i] += assimilated;
                                        if (respired > 0.0f) {
                                            (void)fields_.atomic_deposit_nutrient(nx, ny, respired);
                                        }
                                    }
                                }
                            }
                        }

                        // Lock-free strictly matter-conserving Mouth feeding on Carcasses, FoodCaches & Eggs!
                        if (config_.enable_world_objects && !world_objects_.empty() &&
                            (pool_.energy[i] < pool_.max_energy[i] || pool_.biomass[i] < b.max_biomass)) {
                            uint32_t oidx = kInvalidObjectIdx;
                            float best_od2 = std::numeric_limits<float>::infinity();
                            world_objects_.query_circle(
                                nx, ny, pool_.radius[i] + 6.0f, config_,
                                [&](uint32_t idx, float odx, float ody, float /*d2_xy*/) {
                                    if (std::atomic_ref<const float>(world_objects_.biomass[idx]).load(std::memory_order_relaxed) <= 1e-5f) {
                                        return;
                                    }
                                    const ObjectKind okind_c = static_cast<ObjectKind>(world_objects_.kind[idx]);
                                    const bool is_own_egg_c = (okind_c == ObjectKind::Egg) &&
                                        ((pool_.family_id[i] != 0U && world_objects_.family_id[idx] == pool_.family_id[i]) ||
                                         (world_objects_.parent_id[idx] == pool_.id[i]) ||
                                         (world_objects_.species_id[idx] == pool_.species_id[i] && tr.parental_care >= 0.35f));
                                    if (okind_c == ObjectKind::Egg && (is_own_egg_c || tr.diet < 0.38f)) {
                                        return;
                                    }
                                    const float odz = world_objects_.z[idx] - nz;
                                    const float bite_r = pool_.radius[i] + world_objects_.radius[idx] + 6.0f;
                                    const float d2 = odx * odx + ody * ody + odz * odz;
                                    if (d2 <= bite_r * bite_r && (d2 < best_od2 || (d2 == best_od2 && idx < oidx))) {
                                        best_od2 = d2;
                                        oidx = idx;
                                    }
                                }
                            );
                            if (oidx < world_objects_.count()) {
                                const ObjectKind okind = static_cast<ObjectKind>(world_objects_.kind[oidx]);
                                const float bite_req = config_.graze_rate * ingest_cmd * 1.65f * dt;
                                bool destroyed_egg = false;
                                const float eaten_o = world_objects_.atomic_consume_biomass(
                                    oidx, bite_req, (okind == ObjectKind::Egg) ? &destroyed_egg : nullptr, 0.12f
                                );
                                if (eaten_o > 0.0f) {
                                    float e_scale = config_.energy_per_detritus * 1.45f * std::max(0.35f, scav_eff);
                                    if (okind == ObjectKind::Egg) {
                                        e_scale = config_.energy_per_detritus * 1.60f * std::max(0.45f, scav_eff);
                                        if (destroyed_egg) {
                                            std::atomic_ref<uint64_t>(total_eggs_eaten_).fetch_add(1ULL, std::memory_order_relaxed);
                                        }
                                        if (world_objects_.parent_handle[oidx].is_valid()) {
                                            tls_egg_raid_alerts_[wslot].push_back(EggRaidAlert{
                                                world_objects_.parent_handle[oidx],
                                                pool_.handle_at(i)
                                            });
                                        }
                                    } else if (okind == ObjectKind::FoodCache) {
                                        e_scale = std::max(config_.energy_per_plant * herb_eff,
                                                           config_.energy_per_detritus * scav_eff) * 1.25f;
                                    }
                                    pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + eaten_o * e_scale);
                                    const float assimilated = eaten_o * 0.50f;
                                    const float respired = eaten_o - assimilated;
                                    pool_.biomass[i] += assimilated;
                                    if (respired > 0.0f) {
                                        (void)fields_.atomic_deposit_nutrient(nx, ny, respired);
                                    }
                                }
                            }
                        }
                    } else if (!dormant && (b.grown_count == 1U || b.grown_count < bp.count) &&
                               !has_mouth && !has_photo) {
                        if (pool_.energy[i] < pool_.max_energy[i] || pool_.biomass[i] < b.max_biomass) {
                            const float herb_eff = 1.0f - 0.85f * tr.diet;
                            const float scav_eff = 0.15f + 0.85f * tr.diet;
                            const float p_scale = (b.grown_count == 1U)
                                ? (0.75f * herb_eff + 0.25f)
                                : (0.40f * herb_eff + 0.10f);
                            const float d_scale = (b.grown_count == 1U)
                                ? (0.60f * scav_eff + 0.15f)
                                : (0.50f * scav_eff + 0.10f);
                            const float eaten_p = fields_.atomic_graze_plant(nx, ny, config_.graze_rate * p_scale * dt);
                            const float eaten_d = fields_.atomic_consume_detritus(nx, ny, config_.graze_rate * d_scale * dt);
                            const float total_eaten = eaten_p + eaten_d;
                            if (total_eaten > 0.0f) {
                                const float gained_e = eaten_p * config_.energy_per_plant * std::max(0.25f, herb_eff) +
                                                       eaten_d * config_.energy_per_detritus * std::max(0.25f, scav_eff);
                                pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + gained_e);
                                const float assimilated = total_eaten * 0.45f;
                                const float respired = total_eaten - assimilated;
                                pool_.biomass[i] += assimilated;
                                if (respired > 0.0f) {
                                    (void)fields_.atomic_deposit_nutrient(nx, ny, respired);
                                }
                            }
                        }
                    }

                    if (pool_.biomass[i] > b.max_biomass) {
                        const float waste = pool_.biomass[i] - b.max_biomass;
                        if (fields_.atomic_deposit_nutrient(nx, ny, waste)) {
                            pool_.biomass[i] = b.max_biomass;
                        }
                    }

                    float total_hp_sum = 0.0f;
                    const bool can_regen = !dormant && (pool_.energy[i] > 0.35f * pool_.max_energy[i]);
                    for (uint32_t k = 0; k < bp.count; ++k) {
                        if (!b.is_segment_grown(k)) continue;
                        const float c_max_hp = (bp.count == 1U) ? b.total_max_hp : segment_max_hp(bp.segments[k]);
                        if (can_regen && b.segment_hp[k] < c_max_hp) {
                            const float heal = std::min(c_max_hp - b.segment_hp[k], config_.cell_regen_rate * dt);
                            const float cost = heal * config_.cell_regen_energy_cost;
                            if (pool_.energy[i] > cost + 0.30f * pool_.max_energy[i]) {
                                b.segment_hp[k] += heal;
                                pool_.energy[i] -= cost;
                            }
                        }
                        total_hp_sum += b.segment_hp[k];
                    }
                    b.total_hp = total_hp_sum;
                    pool_.hp[i] = std::clamp(total_hp_sum, 0.0f, pool_.max_hp[i]);

                    const float eff_growth_ratio = (b.grown_count <= 2U)
                        ? std::min(tr.growth_energy_ratio, 0.45f)
                        : tr.growth_energy_ratio;
                    const float eff_growth_cost = (b.grown_count <= 2U)
                        ? (0.75f * config_.cell_growth_energy_cost)
                        : config_.cell_growth_energy_cost;
                    if (!dormant && b.grown_count < bp.count &&
                        pool_.energy[i] >= pool_.max_energy[i] * eff_growth_ratio &&
                        pool_.energy[i] > eff_growth_cost + 2.0f) {
                        const uint32_t next_k = find_next_growth_segment(b, bp);
                        if (next_k < kMaxBodySegments) {
                            const SegmentGene& ng = bp.segments[next_k];
                            const uint32_t p_idx = static_cast<uint32_t>(std::max<int8_t>(0, ng.parent_idx));
                            const Vec3 pj = b.poses[p_idx].local_joint;
                            const Vec3 pt = b.poses[p_idx].local_tip;
                            const Vec3 j_loc = pj + (pt - pj) * ng.attach_u;
                            const Quat q_loc = (b.poses[p_idx].local_orient *
                                                Quat::from_euler_yxz(ng.attach_yaw, ng.attach_pitch, 0.0f) *
                                                Quat::from_euler_yxz(ng.rest_yaw, ng.rest_pitch, 0.0f)).normalized();
                            const Vec3 m_loc = j_loc + q_loc.forward() * (0.5f * ng.length);
                            const float seg_rad = segment_bounding_radius(ng);
                            const Vec3 cand_off = q_new.rotate_vec(m_loc);
                            const float grow_x = nx + cand_off.x;
                            const float grow_y = ny + cand_off.y;
                            const bool grow_in_bounds = !bounded ||
                                (grow_x >= seg_rad && grow_x <= world_w - seg_rad &&
                                 grow_y >= seg_rad && grow_y <= world_h - seg_rad);
                            if (grow_in_bounds && !fields_.is_rock_at(grow_x, grow_y)) {
                                const float seg_bio_cost = segment_biomass_cost(ng);
                                const float surplus_bio = std::max(0.0f, pool_.biomass[i] - b.living_biomass);
                                const float deficit = std::max(0.0f, seg_bio_cost - surplus_bio);
                                float got = 0.0f;
                                bool has_matter = true;
                                if (deficit > 1e-6f) {
                                    got = fields_.atomic_consume_nutrient(nx, ny, deficit);
                                    if (got + 1e-6f < deficit) {
                                        if (got > 0.0f) {
                                            (void)fields_.atomic_deposit_nutrient(nx, ny, got);
                                        }
                                        has_matter = false;
                                    }
                                }
                                if (has_matter) {
                                    pool_.biomass[i] += got;
                                    pool_.energy[i] -= eff_growth_cost;
                                    b.grown_mask |= (1U << next_k);
                                    b.segment_hp[next_k] = 0.5f * segment_max_hp(ng);

                                    const Vec3 d_com = recompute_body_physics(b, bp, config_.linear_drag);
                                    if (d_com.length_sq() > 1e-8f) {
                                        const Vec3 shift = q_new.rotate_vec(d_com);
                                        const float sx = apply_topology_coord(pool_.x[i] + shift.x, world_w, topo);
                                        const float sy = apply_topology_coord(pool_.y[i] + shift.y, world_h, topo);
                                        if (!fields_.is_rock_at(sx, sy)) {
                                            pool_.x[i] = sx;
                                            pool_.y[i] = sy;
                                            const float min_z_g = fields_.sample_height(sx, sy) + core_rz;
                                            pool_.z[i] = std::max(min_z_g, pool_.z[i] + shift.z);
                                        }
                                    }
                                    pool_.sync_body_scalars(i);
                                    ++local_grown;
                                    pose_local_dirty = true;
                                }
                            }
                        }
                    }

                    // Asexual mitosis / budding reproduction.
                    const float asex_bias = 1.0f + 0.25f * (tr.mating_preference - 0.5f);
                    const float req_asex_e = std::max(
                        config_.repro_min_energy * asex_bias,
                        pool_.max_energy[i] * tr.repro_energy_ratio * asex_bias
                    );
                    const float core_rad = segment_bounding_radius(bp.segments[0]);
                    if (config_.enable_reproduction && !dormant && act.want_reproduce_asexual &&
                        mated_this_tick_[i] == 0U && pool_.repro_cooldown[i] == 0U &&
                        pool_.age_ticks[i] >= config_.repro_min_age_ticks &&
                        pool_.energy[i] >= req_asex_e &&
                        reserved_pop.load(std::memory_order_relaxed) < pool_.capacity()) {
                        const float spawn_dist = b.bounding_radius + core_rad * 1.4f;
                        const std::array<Vec2, 4> dirs = {{
                            {-cos_na, -sin_na}, {-sin_na, cos_na}, {sin_na, -cos_na}, {cos_na, sin_na},
                        }};
                        float sx = 0.0f;
                        float sy = 0.0f;
                        Vec2 chosen_dir = dirs[0];
                        bool spot_ok = false;
                        for (const Vec2& d : dirs) {
                            const float raw_x = pool_.x[i] + d.x * spawn_dist;
                            const float raw_y = pool_.y[i] + d.y * spawn_dist;
                            if (bounded && (raw_x < core_rad || raw_x > world_w - core_rad ||
                                            raw_y < core_rad || raw_y > world_h - core_rad)) {
                                continue;
                            }
                            const float wx = apply_topology_coord(raw_x, world_w, topo);
                            const float wy = apply_topology_coord(raw_y, world_h, topo);
                            if (!fields_.is_rock_at(wx, wy)) {
                                sx = wx;
                                sy = wy;
                                chosen_dir = d;
                                spot_ok = true;
                                break;
                            }
                        }
                        if (spot_ok && try_reserve_birth()) {
                            const float zygote_bio = organ_spec(OrganType::Core).biomass_cost;
                            const float surplus_bio = std::max(0.0f, pool_.biomass[i] - b.living_biomass);
                            const float deficit = std::max(0.0f, zygote_bio - surplus_bio);
                            float from_grid = 0.0f;
                            bool has_matter = true;
                            if (deficit > 1e-6f) {
                                from_grid = fields_.atomic_consume_nutrient(sx, sy, deficit);
                                if (from_grid + 1e-6f < deficit) {
                                    if (from_grid > 0.0f) {
                                        (void)fields_.atomic_deposit_nutrient(sx, sy, from_grid);
                                    }
                                    has_matter = false;
                                }
                            }
                            if (has_matter) {
                                const float from_parent = std::min(pool_.biomass[i], std::max(0.0f, zygote_bio - from_grid));
                                const float child_bio = from_grid + from_parent;
                                if (child_bio > 1e-6f) {
                                    pool_.biomass[i] -= from_parent;
                                    const float invested = std::min(
                                        pool_.energy[i] * tr.offspring_energy_share,
                                        std::max(0.0f, pool_.energy[i] - 0.5f)
                                    );
                                    pool_.energy[i] -= invested;
                                    pool_.repro_cooldown[i] = config_.repro_cooldown_ticks;

                                    Rng asex_rng(derive_seed(config_.seed, tick_, pool_.id[i] ^ 0xA5E41337ULL));
                                    Genome child_g = extract_genome(i);
                                    const uint32_t mut_cnt = mutate_genome(
                                        child_g, asex_rng, config_.mutation_rate_scale
                                    );

                                    PendingBirth pb{};
                                    pb.kind = BirthKind::Asexual;
                                    pb.parent_species_id = pool_.species_id[i];
                                    pb.mutation_events = mut_cnt;
                                    pb.desc.x = sx;
                                    pb.desc.y = sy;
                                    pb.desc.z = pool_.z[i];
                                    pb.desc.yaw = wrap_angle(new_angle + asex_rng.uniform_f32(-0.6f, 0.6f));
                                    pb.desc.vx = pool_.vx[i] + chosen_dir.x * 6.0f;
                                    pb.desc.vy = pool_.vy[i] + chosen_dir.y * 6.0f;
                                    pb.desc.vz = pool_.vz[i];
                                    pb.desc.omega_yaw = 0.0f;
                                    pb.desc.species_id = pool_.species_id[i];
                                    pb.desc.flags = kEntityFlagAlive;
                                    pb.desc.use_blueprint = true;
                                    pb.desc.blueprint = child_g.blueprint;
                                    pb.desc.use_brain = true;
                                    pb.desc.brain = child_g.brain;
                                    pb.desc.generation = pool_.generation[i] + 1U;
                                    pb.desc.initial_grown_segments = 1U;
                                    pb.desc.drag_scale = config_.linear_drag;
                                    pb.desc.traits = child_g.traits;
                                    pb.desc.use_traits_color = true;
                                    pb.desc.parent_id = pool_.id[i];
                                    pb.desc.sex = (child_g.traits.sexual_dimorphism < 0.25f)
                                        ? BiologicalSex::Hermaphrodite
                                        : (asex_rng.chance(0.5f) ? BiologicalSex::Male : BiologicalSex::Female);
                                    if (config_.enable_social && tr.parental_care >= 0.25f) {
                                        if (pool_.family_id[i] == 0U) {
                                            pool_.family_id[i] = static_cast<uint32_t>(pool_.id[i]);
                                        }
                                        pb.desc.family_id = pool_.family_id[i];
                                        pb.desc.family_parent = pool_.handle_at(i);
                                        pb.desc.group_id = pool_.group_id[i];
                                        pb.desc.social_role = SocialRole::Juvenile;
                                    }
                                    const bool parent_auto =
                                        EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Photosynthesizer);
                                    const float fix_cost = parent_auto ? 0.0f : (from_grid * 6.0f);
                                    pb.desc.energy = std::max(2.0f, invested * 0.72f - fix_cost);
                                    pb.desc.biomass = child_bio;
                                    pb.lay_as_egg = config_.enable_world_objects && (tr.oviparity >= 0.50f);
                                    tls_pending_births_[wslot].push_back(pb);
                                } else {
                                    if (from_grid > 0.0f) {
                                        (void)fields_.atomic_deposit_detritus(sx, sy, from_grid);
                                    }
                                    reserved_pop.fetch_sub(1U, std::memory_order_relaxed);
                                }
                            } else {
                                reserved_pop.fetch_sub(1U, std::memory_order_relaxed);
                            }
                        }
                    }

                    // Spore / Egg Sac propagule launch.
                    if (!dormant && act.want_spore && pool_.spore_cooldown[i] == 0U &&
                        EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::SporeSac) &&
                        pool_.energy[i] >= pool_.max_energy[i] * tr.spore_energy_ratio &&
                        pool_.energy[i] > config_.spore_launch_energy + 4.0f &&
                        reserved_pop.load(std::memory_order_relaxed) < pool_.capacity()) {
                        uint32_t sac_k = kMaxBodySegments;
                        for (uint32_t k = 0; k < bp.count; ++k) {
                            if (b.is_segment_grown(k) && bp.segments[k].type == OrganType::SporeSac) {
                                sac_k = k;
                                break;
                            }
                        }
                        if (sac_k < kMaxBodySegments) {
                            const Vec3 sac_off = q_new.rotate_vec(b.poses[sac_k].local_mid());
                            const Vec3 wdir = (q_new * b.poses[sac_k].local_orient)
                                                  .forward()
                                                  .normalized({cos_na, sin_na, 0.0f});
                            const float sac_rad = segment_bounding_radius(bp.segments[sac_k]);
                            const float launch_off = sac_rad * 2.2f;
                            const float raw_sx = pool_.x[i] + sac_off.x + wdir.x * launch_off;
                            const float raw_sy = pool_.y[i] + sac_off.y + wdir.y * launch_off;
                            const float raw_sz = pool_.z[i] + sac_off.z + wdir.z * launch_off;
                            const bool spore_in_bounds = !bounded ||
                                (raw_sx >= core_rad && raw_sx <= world_w - core_rad &&
                                 raw_sy >= core_rad && raw_sy <= world_h - core_rad);
                            const float sx = apply_topology_coord(raw_sx, world_w, topo);
                            const float sy = apply_topology_coord(raw_sy, world_h, topo);
                            if (spore_in_bounds && !fields_.is_rock_at(sx, sy) && try_reserve_birth()) {
                                const float spore_bio = organ_spec(OrganType::Core).biomass_cost;
                                const float surplus_bio = std::max(0.0f, pool_.biomass[i] - b.living_biomass);
                                const float deficit = std::max(0.0f, spore_bio - surplus_bio);
                                float from_grid = 0.0f;
                                bool has_matter = true;
                                if (deficit > 1e-6f) {
                                    from_grid = fields_.atomic_consume_nutrient(sx, sy, deficit);
                                    if (from_grid + 1e-6f < deficit) {
                                        if (from_grid > 0.0f) {
                                            (void)fields_.atomic_deposit_nutrient(sx, sy, from_grid);
                                        }
                                        has_matter = false;
                                    }
                                }
                                if (has_matter) {
                                    const float from_parent = std::min(pool_.biomass[i], std::max(0.0f, spore_bio - from_grid));
                                    const float total_spore_bio = from_grid + from_parent;
                                    if (total_spore_bio > 1e-6f) {
                                        pool_.biomass[i] -= from_parent;
                                        pool_.energy[i] -= config_.spore_launch_energy;
                                        pool_.spore_cooldown[i] = config_.spore_cooldown_ticks;

                                        Rng spore_rng(derive_seed(config_.seed, tick_, pool_.id[i] ^ 0x5902E133ULL));
                                        Genome spore_g = extract_genome(i);
                                        const uint32_t mut_cnt = mutate_genome(
                                            spore_g, spore_rng, config_.mutation_rate_scale
                                        );

                                        const float spore_core_rz = std::max(0.5f, spore_g.blueprint.segments[0].radius_y);
                                        const float spore_terr_z = fields_.sample_height(sx, sy);
                                        const float spore_max_z = std::max(sea_z, spore_terr_z) +
                                                                  std::max(64.0f, 0.75f * config_.terrain_height_scale);

                                        PendingBirth pb{};
                                        pb.kind = BirthKind::Spore;
                                        pb.parent_species_id = pool_.species_id[i];
                                        pb.mutation_events = mut_cnt;
                                        pb.desc.x = sx;
                                        pb.desc.y = sy;
                                        pb.desc.z = std::clamp(raw_sz, spore_terr_z + spore_core_rz, spore_max_z);
                                        pb.desc.yaw = new_angle;
                                        pb.desc.vx = pool_.vx[i] + wdir.x * config_.spore_launch_speed;
                                        pb.desc.vy = pool_.vy[i] + wdir.y * config_.spore_launch_speed;
                                        pb.desc.vz = pool_.vz[i] + wdir.z * config_.spore_launch_speed + 2.0f;
                                        pb.desc.omega_yaw = 0.0f;
                                        pb.desc.species_id = pool_.species_id[i];
                                        pb.desc.flags = static_cast<uint8_t>(kEntityFlagAlive | kEntityFlagSpore);
                                        pb.desc.use_blueprint = true;
                                        pb.desc.blueprint = spore_g.blueprint;
                                        pb.desc.use_brain = true;
                                        pb.desc.brain = spore_g.brain;
                                        pb.desc.generation = pool_.generation[i] + 1U;
                                        pb.desc.initial_grown_segments = 1U;
                                        pb.desc.drag_scale = config_.linear_drag;
                                        pb.desc.traits = spore_g.traits;
                                        pb.desc.use_traits_color = true;
                                        pb.desc.parent_id = pool_.id[i];
                                        pb.desc.energy = config_.spore_launch_energy * 0.70f;
                                        pb.desc.biomass = total_spore_bio;
                                        tls_pending_births_[wslot].push_back(pb);
                                    } else {
                                        if (from_grid > 0.0f) {
                                            (void)fields_.atomic_deposit_detritus(sx, sy, from_grid);
                                        }
                                        reserved_pop.fetch_sub(1U, std::memory_order_relaxed);
                                    }
                                } else {
                                    reserved_pop.fetch_sub(1U, std::memory_order_relaxed);
                                }
                            }
                        }
                    }
                }

                // Per-entity social timers & alarm decay (juvenile provisioning & alpha pack broadcast run post-barrier).
                if (config_.enable_social) {
                    const uint32_t alert_att = alert_attacker_dense_[i];
                    if (alert_att != EntityHandle::kInvalidSlot && alert_att < count &&
                        (pool_.flags[i] & (kEntityFlagDormant | kEntityFlagSpore)) == 0U) {
                        pool_.alarm_level[i] = 1.0f;
                        pool_.pack_target[i] = pool_.handle_at(alert_att);
                        pool_.pack_target_timer[i] = 120U;
                    }
                    if (sparred_this_tick_[i] == 0U && pool_.dominance_cooldown[i] > 0U) {
                        --pool_.dominance_cooldown[i];
                    }
                    if (pool_.pack_target_timer[i] > 0U) {
                        --pool_.pack_target_timer[i];
                        if (pool_.pack_target_timer[i] == 0U) {
                            pool_.pack_target[i] = kInvalidHandle;
                        }
                    }
                    if (pool_.dominance_elo[i] != 0.0f) {
                        pool_.dominance_elo[i] *= std::exp(-0.02f * dt);
                        if (std::abs(pool_.dominance_elo[i]) < 1e-4f) {
                            pool_.dominance_elo[i] = 0.0f;
                        }
                    }

                    float al = pool_.alarm_level[i] * std::exp(-0.45f * dt);
                    al = std::max(al, pool_.sensed_group_alarm[i] * 0.80f);
                    if (!is_spore && !dormant) {
                        if (act.social_signal > 0.55f && tr.diet < 0.50f) {
                            al = std::max(al, 0.75f);
                        }
                        const bool fresh_vis =
                            (eff_p_stride == 1U) ||
                            ((pool_.flags[i] & kEntityFlagManualControl) != 0U) ||
                            (((pool_.id[i] + tick_) % eff_p_stride) == 0ULL);
                        const VisionReading& vis_i = pool_.vision[i].threat_or_prey;
                        if (fresh_vis &&
                            vis_i.target_class == VisionTargetClass::Creature &&
                            vis_i.social_rel == VisionSocialRelation::PreyOrThreat &&
                            vis_i.target_dense < count) {
                            if (tr.diet < 0.45f && pool_.diet_cached[vis_i.target_dense] > 0.65f) {
                                al = 1.0f;
                            }
                            if (tr.diet >= 0.50f && tr.pack_coordination >= 0.30f &&
                                (!pool_.is_alive(pool_.pack_target[i]) || pool_.pack_target_timer[i] < 60U)) {
                                pool_.pack_target[i] = pool_.handle_at(vis_i.target_dense);
                                pool_.pack_target_timer[i] = 120U;
                            }
                        }
                    }
                    pool_.alarm_level[i] = (al < 1e-4f) ? 0.0f : std::min(1.0f, al);

                    if (pool_.social_role[i] == SocialRole::Juvenile) {
                        const bool matured =
                            (pool_.age_ticks[i] >= config_.juvenile_bond_max_age_ticks) ||
                            (b.grown_count >= bp.count && pool_.age_ticks[i] >= config_.repro_min_age_ticks);
                        if (matured) {
                            pool_.social_role[i] = (pool_.group_id[i] != 0U)
                                ? ((tr.diet >= 0.55f && tr.pack_coordination >= 0.35f) ? SocialRole::Hunter : SocialRole::Follower)
                                : SocialRole::Solitary;
                            pool_.family_parent[i] = kInvalidHandle;
                        } else {
                            const uint32_t jslot = juv_cnt.fetch_add(1U, std::memory_order_relaxed);
                            active_juveniles_[jslot] = i;
                        }
                    }
                }

                if (pool_.energy[i] <= 0.0f || b.segment_hp[0] <= 0.0f || pool_.hp[i] <= 0.0f) {
                    pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] | kEntityFlagPendingDeath);
                }
            }

            if ((pool_.flags[i] & kEntityFlagPendingDeath) == 0U) {
                pool_.display_cached[i] = std::max(
                    clamp_finite(act.display, 0.0f, 1.0f),
                    clamp_finite(act.court, 0.0f, 1.0f) * 0.85f
                );
                pool_.glow_cached[i] = clamp_finite(act.color_glow, 0.0f, 1.0f);
                update_entity_courtship_scores(i, dt, !is_spore && !dormant);
                if (pose_local_dirty || std::abs(water_blend_now - water_blend_pre) > 1e-3f) {
                    sync_entity_poses(i);
                }

                if (!is_spore && !dormant) {
                    const bool manual_ctrl = (pool_.flags[i] & kEntityFlagManualControl) != 0U;
                    const float eff_drive = (std::abs(act.gait_drive) > 1e-6f || !manual_ctrl) ? act.gait_drive : act.thrust;
                    const float spd = std::sqrt(vx * vx + vy * vy + vz * vz);
                    const float drive_mag = std::abs(eff_drive);
                    const bool is_uw = (nz < sea_z);
                    const float wing_flap_bonus = (b.total_wing_area > 2.0f && !is_uw &&
                        nz > terr_z_now + 2.5f)
                        ? (0.20f * drive_mag)
                        : 0.0f;

                    if (config_.enable_social && act.social_signal > 0.55f) {
                        const bool is_alarm_call = (tr.diet < 0.50f) || (pool_.alarm_level[i] > 0.45f);
                        AcousticEvent cev{};
                        cev.x = nx;
                        cev.y = ny;
                        cev.z = nz;
                        cev.intensity = is_alarm_call ? 0.70f : 0.62f;
                        cev.radius = config_.social_radius * (is_alarm_call ? 0.95f : 0.90f);
                        cev.pitch = is_alarm_call ? 0.85f : 0.55f;
                        cev.source_id = pool_.id[i];
                        cev.species_id = pool_.species_id[i];
                        cev.group_id = pool_.group_id[i];
                        cev.family_id = pool_.family_id[i];
                        cev.kind = is_alarm_call ? SoundKind::Alarm : SoundKind::Rally;
                        cev.is_underwater = is_uw ? 1U : 0U;
                        (void)acoustics_.emit(cev);
                    }

                    constexpr uint32_t kAcousticCallReserve = 128U;
                    if (acoustics_.count() + kAcousticCallReserve < acoustics_.capacity() &&
                        (spd >= 3.5f || drive_mag >= 0.30f || wing_flap_bonus > 0.08f)) {
                        const float mass_f = std::clamp(std::sqrt(std::max(0.25f, pool_.mass[i])) * 0.50f, 0.50f, 1.80f);
                        const float noise = std::clamp(
                            (std::max(0.0f, spd - 3.0f) / 28.0f * (0.45f + 0.55f * drive_mag) + wing_flap_bonus) * mass_f,
                            0.0f, 1.0f
                        );
                        if (noise > 0.05f) {
                            AcousticEvent mev{};
                            mev.x = nx;
                            mev.y = ny;
                            mev.z = nz;
                            mev.intensity = noise;
                            mev.radius = config_.sensor_radius * (0.35f + 1.15f * noise);
                            mev.pitch = std::clamp(0.18f + 0.22f * (spd / 35.0f), 0.0f, 1.0f);
                            mev.source_id = pool_.id[i];
                            mev.species_id = pool_.species_id[i];
                            mev.group_id = pool_.group_id[i];
                            mev.family_id = pool_.family_id[i];
                            mev.kind = SoundKind::Movement;
                            mev.is_underwater = is_uw ? 1U : 0U;
                            (void)acoustics_.emit(mev);
                        }
                    }

                    // Active Milestone B organ triggers queued into worker TLS buffer (zero races).
                    const uint32_t omask = pool_.organ_mask[i];
                    auto& tls_trig = tls_effect_triggers_[wslot];
                    const bool court_vocal_req =
                        (clamp_finite(act.court, 0.0f, 1.0f) > 0.55f) && (pool_.alarm_level[i] < 0.35f);
                    if (EntityPool::mask_has_organ(omask, OrganType::VocalSac) &&
                        pool_.vocal_cooldown[i] == 0U &&
                        (clamp_finite(act.vocal, 0.0f, 1.0f) > 0.50f || court_vocal_req) &&
                        pool_.energy[i] > 1.2f) {
                        uint8_t vparam = 0U;
                        for (uint32_t k = 0; k < bp.count; ++k) {
                            if (b.is_segment_grown(k) && bp.segments[k].type == OrganType::VocalSac) {
                                vparam = static_cast<uint8_t>(bp.segments[k].param % 3U);
                                break;
                            }
                        }
                        if (court_vocal_req &&
                            clamp_finite(act.vocal, 0.0f, 1.0f) <= 0.50f) {
                            vparam = 1U;
                        }
                        const Quat q_ent = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
                        tls_trig.push_back(PendingEffectTrigger{
                            OrganTriggerKind::VocalSac, i, vparam, static_cast<uint8_t>(is_uw ? 1U : 0U),
                            Vec3{nx, ny, nz}, q_ent.forward()
                        });
                    }
                    if (EntityPool::mask_has_organ(omask, OrganType::BioLauncher) &&
                        pool_.launch_cooldown[i] == 0U &&
                        pool_.stun_ticks[i] == 0U &&
                        clamp_finite(act.launch, 0.0f, 1.0f) > 0.55f &&
                        pool_.energy[i] > 1.8f) {
                        const Quat q_ent = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
                        const Vec3 ent_pos{nx, ny, nz};
                        for (uint32_t k = 0; k < bp.count; ++k) {
                            if (b.is_segment_grown(k) && bp.segments[k].type == OrganType::BioLauncher) {
                                const Vec3 tip_w = ent_pos + q_ent.rotate_vec(b.poses[k].local_tip);
                                const Vec3 dir_w = q_ent.rotate_vec(b.poses[k].local_orient.forward()).normalized(q_ent.forward());
                                tls_trig.push_back(PendingEffectTrigger{
                                    OrganTriggerKind::BioLauncher, i,
                                    static_cast<uint8_t>(bp.segments[k].param % 3U),
                                    static_cast<uint8_t>(is_uw ? 1U : 0U), tip_w, dir_w
                                });
                                break;
                            }
                        }
                    }
                    if (EntityPool::mask_has_organ(omask, OrganType::Electrogen) &&
                        pool_.shock_cooldown[i] == 0U &&
                        pool_.stun_ticks[i] == 0U &&
                        clamp_finite(act.shock, 0.0f, 1.0f) > 0.55f &&
                        pool_.energy[i] > 2.2f) {
                        const Quat q_ent = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
                        tls_trig.push_back(PendingEffectTrigger{
                            OrganTriggerKind::Electrogen, i, 0U, static_cast<uint8_t>(is_uw ? 1U : 0U),
                            Vec3{nx, ny, nz}, q_ent.forward()
                        });
                    }
                }
            }
        }
        if (local_grown > 0ULL) {
            std::atomic_ref<uint64_t>(total_cells_grown_).fetch_add(local_grown, std::memory_order_relaxed);
        }
    });

    // Post-2D compact juvenile provisioning pass (<3% of population, <0.05 ms, zero parent-child races!).
    if (config_.enable_social) {
        const uint32_t njuv = juv_cnt.load(std::memory_order_relaxed);
        if (njuv > 1U) {
            std::sort(active_juveniles_.begin(), active_juveniles_.begin() + static_cast<ptrdiff_t>(njuv));
        }
        for (uint32_t ji = 0; ji < njuv; ++ji) {
            const uint32_t i = active_juveniles_[ji];
            if ((pool_.flags[i] & kEntityFlagPendingDeath) != 0U) {
                continue;
            }
            const uint32_t p = pool_.resolve_dense(pool_.family_parent[i]);
            if (p == EntityHandle::kInvalidSlot || p == i || p >= count ||
                (pool_.flags[p] & kEntityFlagPendingDeath) != 0U) {
                pool_.family_parent[i] = kInvalidHandle;
            } else if (config_.enable_ecology &&
                       (pool_.flags[i] & (kEntityFlagDormant | kEntityFlagSpore)) == 0U &&
                       (pool_.flags[p] & (kEntityFlagDormant | kEntityFlagSpore)) == 0U) {
                const Vec2 dp = shortest_delta_vec(
                    {pool_.x[i], pool_.y[i]}, {pool_.x[p], pool_.y[p]},
                    world_w, world_h, topo
                );
                const float feed_lim = 3.8f * (pool_.radius[p] + pool_.radius[i]);
                if (dp.length_sq() <= feed_lim * feed_lim) {
                    const BodyState& b = pool_.body[i];
                    const bool parent_willing =
                        (pool_.traits[p].parental_care >= 0.28f) ||
                        (pool_.actuators[p].share_care > 0.35f);
                    const bool parent_has_surplus = (pool_.energy[p] > 0.52f * pool_.max_energy[p]);
                    const bool juv_needs_e = (pool_.energy[i] < 0.72f * pool_.max_energy[i]);
                    const bool juv_needs_b =
                        (pool_.biomass[i] < b.living_biomass + 0.50f) &&
                        (pool_.biomass[i] < b.max_biomass);
                    if (parent_willing && parent_has_surplus && (juv_needs_e || juv_needs_b)) {
                        float dE = 0.0f;
                        if (juv_needs_e) {
                            const float parent_sur_e = std::max(0.0f, pool_.energy[p] - 0.48f * pool_.max_energy[p]);
                            const float juv_need_e = std::max(0.0f, 0.80f * pool_.max_energy[i] - pool_.energy[i]);
                            dE = std::min({
                                config_.parental_feed_rate * (0.5f + pool_.traits[p].parental_care) * dt,
                                parent_sur_e,
                                juv_need_e
                            });
                        }
                        float dB = 0.0f;
                        if (juv_needs_b) {
                            const float parent_sur_b = std::max(0.0f, pool_.biomass[p] - pool_.body[p].living_biomass);
                            const float juv_room_b = std::max(
                                0.0f,
                                std::min(b.max_biomass, b.living_biomass + 0.55f) - pool_.biomass[i]
                            );
                            dB = std::min({config_.parental_biomass_feed_rate * dt, parent_sur_b, juv_room_b});
                        }
                        if (dE > 1e-6f || dB > 1e-6f) {
                            pool_.energy[p] -= dE;
                            pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + dE * 0.95f);
                            pool_.biomass[p] -= dB;
                            pool_.biomass[i] += dB;
                            if ((pool_.social_activity_flags[p] & kSocialActivityFeeding) == 0U) {
                                ++total_parental_feeds_;
                            }
                            pool_.social_activity_flags[p] = static_cast<uint8_t>(
                                pool_.social_activity_flags[p] | kSocialActivityFeeding
                            );
                            pool_.social_activity_flags[i] = static_cast<uint8_t>(
                                pool_.social_activity_flags[i] | kSocialActivityFeeding
                            );
                            if (pool_.energy[i] <= 0.0f) {
                                pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] | kEntityFlagPendingDeath);
                            } else {
                                pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] & ~kEntityFlagPendingDeath);
                            }
                        }
                    }
                }
            }
            // Cultural transmission: bonded juveniles softly imitate nearby mentor's learned plastic synapses.
            apply_juvenile_social_learning(i, count, dt);
        }
    }

    // Merge TLS Milestone B organ triggers in canonical entity/organ order and commit single-threaded.
    for (const auto& tvec : tls_effect_triggers_) {
        for (const PendingEffectTrigger& trig : tvec) {
            pending_effect_triggers_.push_back(trig);
        }
    }
    if (pending_effect_triggers_.size() > 1U) {
        std::sort(
            pending_effect_triggers_.begin(),
            pending_effect_triggers_.end(),
            [](const PendingEffectTrigger& a, const PendingEffectTrigger& b) noexcept {
                if (a.entity_dense != b.entity_dense) {
                    return a.entity_dense < b.entity_dense;
                }
                return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
            }
        );
    }
    commit_world_effects_and_triggers(dt, sea_z);

    // Flush egg-raid parent alarms sequentially (exact behavioral parity with StrictBitwise, zero races).
    for (const auto& avec : tls_egg_raid_alerts_) {
        for (const EggRaidAlert& al : avec) {
            const uint32_t ep = pool_.resolve_dense(al.parent);
            if (ep != EntityHandle::kInvalidSlot && ep < count && pool_.handle_at(ep) != al.raider) {
                pool_.alarm_level[ep] = 1.0f;
                if (config_.enable_social) {
                    pool_.pack_target[ep] = al.raider;
                    pool_.pack_target_timer[ep] = 120U;
                }
            }
        }
    }

    if (config_.enable_world_objects) {
        commit_world_objects_and_carrying(dt, sea_z, count);
    }

    // Step 2E: Reverse death sweep (<0.15 ms).
    for (uint32_t rev = count; rev > 0U; --rev) {
        const uint32_t i = rev - 1U;
        if ((pool_.flags[i] & kEntityFlagPendingDeath) != 0U) {
            if (pool_.latch_type[i] == LatchType::CarryObject) {
                release_carried_object(i);
            }
            if (pack_hit_this_tick_[i] != 0U) {
                ++total_pack_kills_;
            }
            if (pool_.biomass[i] > 0.0f) {
                const bool allow_carcass = config_.enable_world_objects &&
                    ((pool_.flags[i] & kEntityFlagSpore) == 0U) &&
                    (pool_.biomass[i] >= 0.05f);
                spawn_carcass_or_detritus(
                    pool_.x[i], pool_.y[i], pool_.z[i], pool_.biomass[i],
                    pool_.color_r[i], pool_.color_g[i], pool_.color_b[i],
                    pool_.species_id[i], allow_carcass
                );
            }
            phylogeny_.on_entity_died(pool_.species_id[i], tick_);
            pool_.despawn_dense(i);
            ++total_deaths_;
        }
    }

    // Step 2F: Commit merged TLS pending births + hatched eggs in canonical order.
    for (auto& tvec : tls_pending_births_) {
        for (PendingBirth& pb : tvec) {
            commit_pending_birth(pb);
        }
    }
    for (PendingBirth& pb : pending_births_) {
        commit_pending_birth(pb);
    }

    if (config_.enable_world_objects) {
        world_objects_.rebuild_spatial_grid(config_);
    }

    if (config_.enable_micro_fauna) {
        micro_pool_.phase2_commit(fields_, config_, tick_, &thread_pool_);
        micro_pool_.rebuild_spatial_grid(config_, &thread_pool_, false);
    }
    acoustics_.rebuild_spatial_grid(config_);
}

void Simulation::commit_world_effects_and_triggers(float dt, float sea_z) noexcept {
    const uint32_t ent_count = pool_.count();
    const float world_w = config_.world_width;
    const float world_h = config_.world_height;
    const Topology topo = config_.topology;

    // 1. Process active organ triggers (VocalSac, BioLauncher, Electrogen).
    for (const PendingEffectTrigger& trig : pending_effect_triggers_) {
        const uint32_t i = trig.entity_dense;
        if (i >= ent_count || (pool_.flags[i] & kEntityFlagPendingDeath) != 0U) {
            continue;
        }
        const bool is_uw = (trig.underwater != 0U);

        if (trig.kind == OrganTriggerKind::VocalSac) {
            if (pool_.vocal_cooldown[i] > 0U || pool_.energy[i] <= 1.2f) {
                continue;
            }
            pool_.energy[i] = std::max(0.0f, pool_.energy[i] - 0.25f);
            pool_.vocal_cooldown[i] = 36U;

            SoundKind sk = SoundKind::Alarm;
            float pitch_v = 0.85f;
            float rad_mult = 1.45f;
            float cr = 1.0f, cg = 0.42f, cb = 0.35f;
            if (trig.param == 1U ||
                (clamp_finite(pool_.actuators[i].court, 0.0f, 1.0f) > 0.55f && pool_.alarm_level[i] < 0.35f)) {
                sk = SoundKind::Courtship;
                pitch_v = 0.55f;
                rad_mult = 1.35f;
                cr = 0.96f; cg = 0.50f; cb = 0.82f;
                pool_.courtship_song_score[i] = 1.0f;
            } else if (trig.param == 2U) {
                sk = SoundKind::Rally;
                pitch_v = 0.35f;
                rad_mult = 1.40f;
                cr = 0.35f; cg = 0.88f; cb = 0.95f;
                pool_.courtship_song_score[i] = std::max(pool_.courtship_song_score[i], 0.35f);
            }
            const float call_radius = std::max(config_.social_radius, config_.sensor_radius) * rad_mult;

            AcousticEvent ev{};
            ev.x = trig.origin.x;
            ev.y = trig.origin.y;
            ev.z = trig.origin.z;
            ev.intensity = 1.15f;
            ev.radius = call_radius;
            ev.pitch = pitch_v;
            ev.source_id = pool_.id[i];
            ev.species_id = pool_.species_id[i];
            ev.group_id = pool_.group_id[i];
            ev.family_id = pool_.family_id[i];
            ev.kind = sk;
            ev.is_underwater = trig.underwater;
            (void)acoustics_.emit(ev);

            WorldEffectDesc ring{};
            ring.kind = WorldEffectKind::AcousticRing;
            ring.source_id = pool_.id[i];
            ring.source_species = pool_.species_id[i];
            ring.x = trig.origin.x;
            ring.y = trig.origin.y;
            ring.z = trig.origin.z;
            ring.radius = std::max(2.5f, pool_.radius[i] * 0.8f);
            ring.max_radius = std::min(96.0f, call_radius * 0.40f);
            ring.color_r = cr;
            ring.color_g = cg;
            ring.color_b = cb;
            ring.payload = pitch_v;
            ring.max_age_ticks = 32U;
            ring.flags = is_uw ? kWorldEffectFlagUnderwater : 0U;
            (void)world_effects_.spawn(ring);
        } else if (trig.kind == OrganTriggerKind::BioLauncher) {
            if (pool_.launch_cooldown[i] > 0U || pool_.energy[i] <= 1.8f) {
                continue;
            }
            const Vec3 launch_dir = trig.dir.normalized({1.0f, 0.0f, 0.0f});
            if (trig.param == 0U) {
                // Silk/Web snare projectile
                pool_.energy[i] = std::max(0.0f, pool_.energy[i] - 0.85f);
                pool_.launch_cooldown[i] = 90U;
                WorldEffectDesc bolt{};
                bolt.kind = WorldEffectKind::SilkProjectile;
                bolt.source_id = pool_.id[i];
                bolt.source_species = pool_.species_id[i];
                bolt.x = apply_topology_coord(trig.origin.x + launch_dir.x * 1.5f, world_w, topo);
                bolt.y = apply_topology_coord(trig.origin.y + launch_dir.y * 1.5f, world_h, topo);
                bolt.z = trig.origin.z + launch_dir.z * 1.5f;
                const float spd = is_uw ? 64.0f : 82.0f;
                bolt.vx = launch_dir.x * spd;
                bolt.vy = launch_dir.y * spd;
                bolt.vz = launch_dir.z * spd;
                bolt.radius = 2.6f;
                bolt.max_radius = 2.6f;
                bolt.color_r = 0.92f;
                bolt.color_g = 0.95f;
                bolt.color_b = 1.00f;
                bolt.payload = 150.0f; // web_ticks duration
                bolt.max_age_ticks = 60U;
                bolt.flags = is_uw ? kWorldEffectFlagUnderwater : 0U;
                (void)world_effects_.spawn(bolt);
            } else if (trig.param == 1U) {
                // Ink/Smoke LOS-occluding escape cloud (4s = 240 ticks)
                pool_.energy[i] = std::max(0.0f, pool_.energy[i] - 1.10f);
                pool_.launch_cooldown[i] = 150U;
                WorldEffectDesc cloud{};
                cloud.kind = WorldEffectKind::InkCloud;
                cloud.source_id = pool_.id[i];
                cloud.source_species = pool_.species_id[i];
                cloud.x = apply_topology_coord(trig.origin.x, world_w, topo);
                cloud.y = apply_topology_coord(trig.origin.y, world_h, topo);
                cloud.z = trig.origin.z;
                cloud.radius = 5.5f;
                cloud.max_radius = 26.0f;
                cloud.color_r = is_uw ? 0.08f : 0.22f;
                cloud.color_g = is_uw ? 0.09f : 0.20f;
                cloud.color_b = is_uw ? 0.18f : 0.24f;
                cloud.payload = 1.0f;
                cloud.max_age_ticks = 240U;
                cloud.flags = is_uw ? kWorldEffectFlagUnderwater : 0U;
                (void)world_effects_.spawn(cloud);
            } else {
                // Spit Venom toxic globule
                pool_.energy[i] = std::max(0.0f, pool_.energy[i] - 0.95f);
                pool_.launch_cooldown[i] = 75U;
                WorldEffectDesc glob{};
                glob.kind = WorldEffectKind::VenomGlobule;
                glob.source_id = pool_.id[i];
                glob.source_species = pool_.species_id[i];
                glob.x = apply_topology_coord(trig.origin.x + launch_dir.x * 1.5f, world_w, topo);
                glob.y = apply_topology_coord(trig.origin.y + launch_dir.y * 1.5f, world_h, topo);
                glob.z = trig.origin.z + launch_dir.z * 1.5f;
                const float spd = is_uw ? 68.0f : 88.0f;
                glob.vx = launch_dir.x * spd;
                glob.vy = launch_dir.y * spd;
                glob.vz = launch_dir.z * spd;
                glob.radius = 2.2f;
                glob.max_radius = 2.2f;
                glob.color_r = 0.45f;
                glob.color_g = 0.98f;
                glob.color_b = 0.22f;
                glob.payload = 1.35f; // base toxin dose
                glob.max_age_ticks = 45U;
                glob.flags = is_uw ? kWorldEffectFlagUnderwater : 0U;
                (void)world_effects_.spawn(glob);
            }
        } else if (trig.kind == OrganTriggerKind::Electrogen) {
            if (pool_.shock_cooldown[i] > 0U || pool_.energy[i] <= 2.2f) {
                continue;
            }
            pool_.energy[i] = std::max(0.0f, pool_.energy[i] - 1.80f);
            pool_.shock_cooldown[i] = 120U;

            const float shock_range = is_uw ? 48.0f : 24.0f;
            const float shock_range_sq = shock_range * shock_range;
            uint32_t arcs_spawned = 0U;
            const float* xs = pool_.x.data();
            const float* ys = pool_.y.data();
            const float* radii = pool_.radius.data();

            spatial_hash_.query_circle(
                trig.origin.x, trig.origin.y, shock_range + pool_.radius[i],
                xs, ys, radii, true,
                [&](uint32_t j, float dx, float dy, float /*d2*/) {
                    if (j == i || j >= ent_count) {
                        return;
                    }
                    if ((pool_.flags[j] & (kEntityFlagPendingDeath | kEntityFlagSpore)) != 0U) {
                        return;
                    }
                    const float dz = pool_.z[j] - trig.origin.z;
                    const float dist3_sq = dx * dx + dy * dy + dz * dz;
                    const float eff_r = shock_range + pool_.radius[j];
                    if (dist3_sq > eff_r * eff_r) {
                        return;
                    }
                    const float falloff = std::clamp(
                        1.0f - std::sqrt(dist3_sq) / std::max(eff_r, 1.0f),
                        0.25f, 1.0f
                    );
                    const float drain = std::min(pool_.energy[j] * 0.22f, 4.0f * falloff);
                    pool_.energy[j] = std::max(0.0f, pool_.energy[j] - drain);
                    const uint16_t stun_dur = static_cast<uint16_t>(std::lround(30.0f + 30.0f * falloff));
                    if (pool_.stun_ticks[j] < stun_dur) {
                        pool_.stun_ticks[j] = stun_dur;
                    }
                    pool_.alarm_level[j] = std::max(pool_.alarm_level[j], 0.90f);
                    if (config_.enable_ecology && pool_.energy[j] <= 0.0f) {
                        pool_.flags[j] = static_cast<uint8_t>(pool_.flags[j] | kEntityFlagPendingDeath);
                    }
                    if (arcs_spawned < 4U) {
                        WorldEffectDesc arc{};
                        arc.kind = WorldEffectKind::ElectricPulse;
                        arc.source_id = pool_.id[i];
                        arc.source_species = pool_.species_id[i];
                        arc.target_handle = pool_.handle_at(j);
                        arc.x = trig.origin.x;
                        arc.y = trig.origin.y;
                        arc.z = trig.origin.z;
                        arc.vx = pool_.x[j];
                        arc.vy = pool_.y[j];
                        arc.vz = pool_.z[j];
                        arc.radius = 2.0f;
                        arc.max_radius = shock_range;
                        arc.color_r = 0.25f;
                        arc.color_g = 0.92f;
                        arc.color_b = 1.00f;
                        arc.max_age_ticks = 14U;
                        arc.flags = static_cast<uint8_t>(
                            (is_uw ? kWorldEffectFlagUnderwater : 0U) | kWorldEffectFlagHasEndpoint
                        );
                        (void)world_effects_.spawn(arc);
                        ++arcs_spawned;
                    }
                }
            );

            // Always spawn a visible expanding shockwave ring at emitter
            (void)shock_range_sq;
            WorldEffectDesc pulse{};
            pulse.kind = WorldEffectKind::ElectricPulse;
            pulse.source_id = pool_.id[i];
            pulse.source_species = pool_.species_id[i];
            pulse.x = trig.origin.x;
            pulse.y = trig.origin.y;
            pulse.z = trig.origin.z;
            pulse.radius = std::max(3.0f, pool_.radius[i]);
            pulse.max_radius = shock_range;
            pulse.color_r = 0.25f;
            pulse.color_g = 0.92f;
            pulse.color_b = 1.00f;
            pulse.max_age_ticks = 16U;
            pulse.flags = is_uw ? kWorldEffectFlagUnderwater : 0U;
            (void)world_effects_.spawn(pulse);
        }
    }
    pending_effect_triggers_.clear();

    // 2. Advance active WorldEffectPool entries (reverse dense order for safe O(1) swap-and-pop).
    const float* xs = pool_.x.data();
    const float* ys = pool_.y.data();
    const float* radii = pool_.radius.data();
    const uint32_t eff_cnt = world_effects_.count();

    for (uint32_t rev = eff_cnt; rev > 0U; --rev) {
        const uint32_t e = rev - 1U;
        ++world_effects_.age_ticks[e];
        if (world_effects_.age_ticks[e] >= world_effects_.max_age_ticks[e]) {
            world_effects_.despawn_dense(e);
            continue;
        }

        const auto ek = static_cast<WorldEffectKind>(world_effects_.kind[e]);
        const float age_f = static_cast<float>(world_effects_.age_ticks[e]) /
                            static_cast<float>(std::max<uint16_t>(world_effects_.max_age_ticks[e], 1U));

        if (ek == WorldEffectKind::InkCloud) {
            // Fast initial bloom followed by gradual drift
            const float bloom = 1.0f - (1.0f - age_f) * (1.0f - age_f) * (1.0f - age_f);
            world_effects_.radius[e] = 5.5f + (world_effects_.max_radius[e] - 5.5f) * bloom;
            const Vec2 fl = fields_.sample_flow(world_effects_.x[e], world_effects_.y[e]);
            world_effects_.x[e] = apply_topology_coord(world_effects_.x[e] + fl.x * 0.20f * dt, world_w, topo);
            world_effects_.y[e] = apply_topology_coord(world_effects_.y[e] + fl.y * 0.20f * dt, world_h, topo);
        } else if (ek == WorldEffectKind::AcousticRing ||
                   (ek == WorldEffectKind::ElectricPulse &&
                    (world_effects_.flags[e] & kWorldEffectFlagHasEndpoint) == 0U)) {
            world_effects_.radius[e] += (world_effects_.max_radius[e] - world_effects_.radius[e]) *
                                        std::min(1.0f, 7.0f * dt);
        } else if (ek == WorldEffectKind::WebAnchor) {
            const uint32_t td = pool_.resolve_dense(world_effects_.target_handle[e]);
            if (td == EntityHandle::kInvalidSlot || td >= ent_count ||
                (pool_.flags[td] & kEntityFlagPendingDeath) != 0U ||
                pool_.web_ticks[td] == 0U) {
                world_effects_.despawn_dense(e);
                continue;
            }
            world_effects_.vx[e] = pool_.x[td];
            world_effects_.vy[e] = pool_.y[td];
            world_effects_.vz[e] = pool_.z[td];
        } else if (ek == WorldEffectKind::SilkProjectile || ek == WorldEffectKind::VenomGlobule) {
            const bool uw = (world_effects_.z[e] < sea_z);
            const float drag_f = std::exp(-(uw ? 1.8f : 0.45f) * dt);
            world_effects_.vx[e] *= drag_f;
            world_effects_.vy[e] *= drag_f;
            world_effects_.vz[e] = (world_effects_.vz[e] - (uw ? 2.5f : 14.0f) * dt) * drag_f;

            const float nx = world_effects_.x[e] + world_effects_.vx[e] * dt;
            const float ny = world_effects_.y[e] + world_effects_.vy[e] * dt;
            const float nz = world_effects_.z[e] + world_effects_.vz[e] * dt;

            if (topo == Topology::Bounded && (nx < 0.0f || nx >= world_w || ny < 0.0f || ny >= world_h)) {
                world_effects_.despawn_dense(e);
                continue;
            }
            const float wx = apply_topology_coord(nx, world_w, topo);
            const float wy = apply_topology_coord(ny, world_h, topo);
            const float terr_h = fields_.sample_height(wx, wy);
            if (nz <= terr_h || (fields_.is_rock_at(wx, wy) && nz <= terr_h + kRockBarrierHeight)) {
                world_effects_.despawn_dense(e);
                continue;
            }
            world_effects_.x[e] = wx;
            world_effects_.y[e] = wy;
            world_effects_.z[e] = nz;

            // Check hit against living non-source entities
            uint32_t hit_dense = EntityHandle::kInvalidSlot;
            float best_d2 = 1e30f;
            const uint64_t src_id = world_effects_.source_id[e];
            const float pr = world_effects_.radius[e];
            if (ent_count > 0U) {
                spatial_hash_.query_circle(
                    wx, wy, pr + 20.0f, xs, ys, radii, true,
                    [&](uint32_t j, float dx, float dy, float /*d2*/) {
                        if (j >= ent_count || pool_.id[j] == src_id) {
                            return;
                        }
                        if ((pool_.flags[j] & (kEntityFlagPendingDeath | kEntityFlagSpore)) != 0U) {
                            return;
                        }
                        const float dz = pool_.z[j] - nz;
                        const float hit_r = pr + pool_.radius[j];
                        const float d3_sq = dx * dx + dy * dy + dz * dz;
                        if (d3_sq <= hit_r * hit_r &&
                            (d3_sq < best_d2 || (d3_sq == best_d2 && j < hit_dense))) {
                            best_d2 = d3_sq;
                            hit_dense = j;
                        }
                    }
                );
            }
            if (hit_dense != EntityHandle::kInvalidSlot) {
                if (ek == WorldEffectKind::SilkProjectile) {
                    const uint16_t dur = static_cast<uint16_t>(std::clamp(world_effects_.payload[e], 60.0f, 300.0f));
                    if (pool_.web_ticks[hit_dense] < dur) {
                        pool_.web_ticks[hit_dense] = dur;
                    }
                    const uint16_t eff_dur = pool_.web_ticks[hit_dense];
                    const float anchor_z = std::max(
                        fields_.sample_height(pool_.x[hit_dense], pool_.y[hit_dense]) + 0.5f,
                        pool_.z[hit_dense] - pool_.radius[hit_dense] * 0.5f
                    );
                    pool_.web_anchor_x[hit_dense] = pool_.x[hit_dense];
                    pool_.web_anchor_y[hit_dense] = pool_.y[hit_dense];
                    pool_.web_anchor_z[hit_dense] = anchor_z;
                    pool_.vx[hit_dense] *= 0.50f;
                    pool_.vy[hit_dense] *= 0.50f;
                    pool_.vz[hit_dense] *= 0.50f;
                    pool_.alarm_level[hit_dense] = std::max(pool_.alarm_level[hit_dense], 0.75f);

                    const EntityHandle hit_handle = pool_.handle_at(hit_dense);
                    uint32_t existing_anchor = EntityHandle::kInvalidSlot;
                    const uint32_t cur_we_cnt = world_effects_.count();
                    const uint8_t web_anchor_raw = static_cast<uint8_t>(WorldEffectKind::WebAnchor);
                    for (uint32_t w = 0; w < cur_we_cnt; ++w) {
                        if (world_effects_.kind[w] == web_anchor_raw &&
                            world_effects_.target_handle[w] == hit_handle) {
                            existing_anchor = w;
                            break;
                        }
                    }

                    if (existing_anchor != EntityHandle::kInvalidSlot) {
                        // Refresh existing WebAnchor in-place rather than leaking duplicate stale tethers.
                        world_effects_.source_id[existing_anchor] = src_id;
                        world_effects_.source_species[existing_anchor] = world_effects_.source_species[e];
                        world_effects_.x[existing_anchor] = pool_.x[hit_dense];
                        world_effects_.y[existing_anchor] = pool_.y[hit_dense];
                        world_effects_.z[existing_anchor] = anchor_z;
                        world_effects_.vx[existing_anchor] = pool_.x[hit_dense];
                        world_effects_.vy[existing_anchor] = pool_.y[hit_dense];
                        world_effects_.vz[existing_anchor] = pool_.z[hit_dense];
                        world_effects_.age_ticks[existing_anchor] = 0U;
                        world_effects_.max_age_ticks[existing_anchor] = static_cast<uint16_t>(
                            eff_dur + (existing_anchor < e ? 1U : 0U)
                        );
                        world_effects_.despawn_dense(e);
                    } else {
                        WorldEffectDesc tether{};
                        tether.kind = WorldEffectKind::WebAnchor;
                        tether.source_id = src_id;
                        tether.source_species = world_effects_.source_species[e];
                        tether.target_handle = hit_handle;
                        tether.x = pool_.x[hit_dense];
                        tether.y = pool_.y[hit_dense];
                        tether.z = anchor_z;
                        tether.vx = pool_.x[hit_dense];
                        tether.vy = pool_.y[hit_dense];
                        tether.vz = pool_.z[hit_dense];
                        tether.radius = 2.0f;
                        tether.max_radius = 2.0f;
                        tether.color_r = 0.92f;
                        tether.color_g = 0.95f;
                        tether.color_b = 1.00f;
                        tether.max_age_ticks = eff_dur;
                        tether.flags = kWorldEffectFlagHasEndpoint;
                        world_effects_.despawn_dense(e);
                        (void)world_effects_.spawn(tether);
                    }
                } else {
                    const float res = pool_.traits[hit_dense].toxin_resistance;
                    const float dose = world_effects_.payload[e] * (1.0f - 0.70f * res);
                    pool_.toxin_load[hit_dense] = std::min(10.0f, pool_.toxin_load[hit_dense] + dose);
                    pool_.alarm_level[hit_dense] = std::max(pool_.alarm_level[hit_dense], 0.85f);
                    world_effects_.despawn_dense(e);
                }
            }
        }
    }

    world_effects_.rebuild_ink_index();
}

void Simulation::release_carried_object(uint32_t i) noexcept {
    if (i >= pool_.count()) {
        return;
    }
    const WorldObjectHandle oh = pool_.carried_object_handle[i];
    if (oh.is_valid()) {
        const uint32_t od = world_objects_.resolve_dense(oh);
        if (od != WorldObjectHandle::kInvalidSlot) {
            world_objects_.carrier_handle[od] = kInvalidHandle;
            world_objects_.flags[od] = static_cast<uint8_t>(world_objects_.flags[od] & ~kWorldObjectFlagCarried);
            world_objects_.vx[od] = pool_.vx[i] * 0.45f;
            world_objects_.vy[od] = pool_.vy[i] * 0.45f;
            world_objects_.vz[od] = 0.0f;
        }
    }
    if (pool_.latch_type[i] == LatchType::CarryObject) {
        pool_.latch_type[i] = LatchType::None;
    }
    pool_.carried_object_handle[i] = kInvalidObjectHandle;
}

void Simulation::spawn_carcass_or_detritus(
    float px,
    float py,
    float pz,
    float bio,
    float r,
    float g,
    float b,
    uint32_t species_id,
    bool allow_carcass
) noexcept {
    if (!std::isfinite(bio) || bio <= 0.0f) {
        return;
    }
    if (allow_carcass && !world_objects_.full()) {
        const float wx = apply_topology_coord(px, config_.world_width, config_.topology);
        const float wy = apply_topology_coord(py, config_.world_height, config_.topology);
        const float terr_z = fields_.sample_height(wx, wy);
        const float rad = std::clamp(1.6f + std::sqrt(bio) * 1.45f, 1.5f, 7.5f);
        WorldObjectDesc od{};
        od.kind = ObjectKind::Carcass;
        od.x = wx;
        od.y = wy;
        od.z = std::max(terr_z + rad * 0.55f, pz);
        od.radius = rad;
        od.biomass = bio;
        od.energy = bio * config_.energy_per_detritus * 1.45f;
        // Slightly desaturated meat/bone tint blended with deceased species color
        od.color_r = std::clamp(0.45f * r + 0.34f, 0.0f, 1.0f);
        od.color_g = std::clamp(0.45f * g + 0.22f, 0.0f, 1.0f);
        od.color_b = std::clamp(0.45f * b + 0.16f, 0.0f, 1.0f);
        od.species_id = species_id;
        od.max_age_ticks = 4800U;
        if (world_objects_.spawn(od, nullptr).is_valid()) {
            ++total_carcasses_spawned_;
            return;
        }
    }
    (void)fields_.deposit_detritus(px, py, bio);
}

void Simulation::commit_pending_birth(PendingBirth& pb) noexcept {
    const float world_w = config_.world_width;
    const float world_h = config_.world_height;
    const Topology topo = config_.topology;

    pb.desc.x = apply_topology_coord(pb.desc.x, world_w, topo);
    pb.desc.y = apply_topology_coord(pb.desc.y, world_h, topo);

    // Oviparous egg-laying path (strictly matter-conserving: holds exact zygote biomass + Genome).
    if (pb.lay_as_egg && pb.kind != BirthKind::Spore && config_.enable_world_objects && !world_objects_.full()) {
        Genome egg_g{};
        egg_g.blueprint = pb.desc.blueprint;
        egg_g.traits = pb.desc.traits;
        egg_g.brain = pb.desc.brain;
        sanitize_genome(egg_g);

        const float terr_z = fields_.sample_height(pb.desc.x, pb.desc.y);
        const float egg_rad = std::clamp(1.6f + std::sqrt(std::max(0.1f, pb.desc.biomass)) * 1.15f, 1.6f, 3.6f);
        WorldObjectDesc ed{};
        ed.kind = ObjectKind::Egg;
        ed.x = pb.desc.x;
        ed.y = pb.desc.y;
        ed.z = std::max(terr_z + egg_rad * 0.65f, pb.desc.z);
        ed.radius = egg_rad;
        ed.biomass = pb.desc.biomass;
        ed.energy = pb.desc.energy;
        ed.color_r = std::clamp(0.65f * egg_g.traits.base_r + 0.30f, 0.0f, 1.0f);
        ed.color_g = std::clamp(0.65f * egg_g.traits.base_g + 0.28f, 0.0f, 1.0f);
        ed.color_b = std::clamp(0.65f * egg_g.traits.base_b + 0.24f, 0.0f, 1.0f);
        ed.species_id = pb.parent_species_id;
        ed.family_id = pb.desc.family_id;
        ed.group_id = pb.desc.group_id;
        ed.generation = pb.desc.generation;
        ed.parent_id = pb.desc.parent_id;
        ed.parent_handle = pb.desc.family_parent;
        ed.max_age_ticks = std::max<uint32_t>(config_.egg_incubation_ticks * 5U, 900U);
        ed.birth_kind = static_cast<uint8_t>(pb.kind);
        ed.sex = static_cast<uint8_t>(pb.desc.sex);
        ed.mutation_events = pb.mutation_events;
        if (world_objects_.spawn(ed, &egg_g).is_valid()) {
            ++total_eggs_laid_;
            if (pb.is_courtship_mating) {
                ++total_courtship_matings_;
            }
            return;
        }
    }

    const EntityHandle sh = pool_.spawn(pb.desc);
    if (sh.is_valid()) {
        ++total_spawns_;
        total_mutations_ += pb.mutation_events;
        if (pb.from_egg) {
            ++total_eggs_hatched_;
        }
        const uint32_t idx = pool_.resolve_dense(sh);
        if (idx != EntityHandle::kInvalidSlot) {
            // All newborn zygotes/spores start at 50% Core HP so offspring tissue energy strictly
            // obeys thermodynamic conservation against biting (mouth_bite_energy_gain < cell_regen_energy_cost).
            // Oviparous hatchlings may mature embryonic Core HP during incubation ONLY by paying the
            // full `cell_regen_energy_cost` out of surplus parent-invested yolk energy above the
            // early-juvenile segment-budding reserve (50% max_energy) so hatchlings emerge ready to grow!
            const float core_full_hp = pool_.body[idx].segment_hp[0];
            float start_hp = core_full_hp * 0.50f;
            if (pb.from_egg && config_.cell_regen_energy_cost > 0.0f) {
                const float reserve_e = std::max(12.0f, pool_.max_energy[idx] * 0.50f);
                const float avail_yolk = std::max(0.0f, pool_.energy[idx] - reserve_e);
                const float max_heal = core_full_hp - start_hp;
                const float paid_heal = std::min(max_heal, avail_yolk / config_.cell_regen_energy_cost);
                if (paid_heal > 0.0f) {
                    start_hp += paid_heal;
                    pool_.energy[idx] = std::max(2.0f, pool_.energy[idx] - paid_heal * config_.cell_regen_energy_cost);
                }
            }
            pool_.body[idx].segment_hp[0] = start_hp;
            pool_.body[idx].total_hp = pool_.body[idx].segment_hp[0];
            pool_.hp[idx] = pool_.body[idx].total_hp;
            pool_.brain_state[idx].prev_hp_frac = pool_.hp[idx] / std::max(pool_.max_hp[idx], 1e-4f);

            const float terr_z = fields_.sample_height(pool_.x[idx], pool_.y[idx]);
            const float clearance = compute_standing_clearance(pool_.blueprint[idx], pool_.body[idx]);
            if (pool_.z[idx] < terr_z + clearance) {
                pool_.z[idx] = terr_z + clearance;
            }
            sync_entity_poses(idx);
            pool_.dominance_score[idx] = compute_entity_dominance(idx);

            const Genome child_g = extract_genome(idx);
            const uint32_t assigned_sid = phylogeny_.classify_offspring(
                pb.parent_species_id,
                child_g,
                pool_.id[idx],
                tick_,
                config_.speciation_threshold
            );
            pool_.species_id[idx] = assigned_sid;
            phylogeny_.on_entity_spawned(assigned_sid, pool_.generation[idx], tick_);
        }
        if (pb.kind == BirthKind::Spore) {
            ++total_spores_launched_;
        } else if (pb.kind == BirthKind::Asexual) {
            ++total_asexual_births_;
        } else {
            ++total_sexual_births_;
            if (!pb.from_egg && pb.is_courtship_mating) {
                ++total_courtship_matings_;
            }
        }
    } else if (pb.desc.biomass > 0.0f) {
        (void)fields_.deposit_detritus(pb.desc.x, pb.desc.y, pb.desc.biomass);
    }
}

void Simulation::commit_world_objects_and_carrying(
    float dt,
    float sea_z,
    uint32_t active_entity_count
) noexcept {
    const float world_w = config_.world_width;
    const float world_h = config_.world_height;
    const Topology topo = config_.topology;
    const bool bounded = (topo == Topology::Bounded);

    // 1. Validate active CarryObject latches, move carried objects to Grip tip, handle Grip pickups & FoodCache hoarding.
    for (uint32_t i = 0; i < active_entity_count; ++i) {
        const bool is_dead = (pool_.flags[i] & kEntityFlagPendingDeath) != 0U;
        const bool is_spore = (pool_.flags[i] & kEntityFlagSpore) != 0U;
        const bool is_dormant = (pool_.flags[i] & kEntityFlagDormant) != 0U;
        const ActuatorState& act = pool_.actuators[i];
        const float carry_cmd = clamp_finite(act.carry, 0.0f, 1.0f);

        if (pool_.latch_type[i] == LatchType::CarryObject) {
            const uint8_t lcell = pool_.latch_local_cell[i];
            const uint32_t od = world_objects_.resolve_dense(pool_.carried_object_handle[i]);
            const bool valid = !is_dead && !is_spore && !is_dormant && pool_.stun_ticks[i] == 0U &&
                               carry_cmd > 0.40f &&
                               od != WorldObjectHandle::kInvalidSlot &&
                               world_objects_.biomass[od] > 1e-5f &&
                               pool_.body[i].is_segment_grown(lcell) &&
                               pool_.blueprint[i].segments[lcell].type == OrganType::Grip;
            if (!valid) {
                release_carried_object(i);
            } else {
                const Quat q_c = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
                const Vec3 tip_off = q_c.rotate_vec(pool_.body[i].poses[lcell].local_tip);
                float ox = apply_topology_coord(pool_.x[i] + tip_off.x, world_w, topo);
                float oy = apply_topology_coord(pool_.y[i] + tip_off.y, world_h, topo);
                float otz = fields_.sample_height(ox, oy);
                const float orad = std::max(0.5f, world_objects_.radius[od]);
                if (fields_.is_rock_at(ox, oy) &&
                    (pool_.z[i] + tip_off.z - orad) <= (otz + kRockBarrierHeight) &&
                    !fields_.is_rock_at(pool_.x[i], pool_.y[i])) {
                    ox = pool_.x[i];
                    oy = pool_.y[i];
                    otz = fields_.sample_height(ox, oy);
                }
                const float oz = std::max(otz + orad * 0.5f, pool_.z[i] + tip_off.z);
                world_objects_.x[od] = ox;
                world_objects_.y[od] = oy;
                world_objects_.z[od] = oz;
                world_objects_.vx[od] = pool_.vx[i];
                world_objects_.vy[od] = pool_.vy[i];
                world_objects_.vz[od] = pool_.vz[i];
                world_objects_.carrier_handle[od] = pool_.handle_at(i);
                world_objects_.flags[od] = static_cast<uint8_t>(world_objects_.flags[od] | kWorldObjectFlagCarried);
                pool_.latch_anchor_x[i] = ox;
                pool_.latch_anchor_y[i] = oy;
                pool_.latch_anchor_z[i] = oz;
                if (config_.enable_ecology) {
                    const float carry_cost = 0.08f * world_objects_.biomass[od] * dt;
                    pool_.energy[i] = std::max(0.0f, pool_.energy[i] - carry_cost);
                }
            }
            continue;
        }

        if (is_dead || is_spore || is_dormant || pool_.stun_ticks[i] > 0U) {
            continue;
        }

        // 1B. Grip pickup of nearby uncarried WorldObject when O_CARRY > 0.5.
        if (pool_.latch_type[i] == LatchType::None && carry_cmd > 0.50f &&
            !world_objects_.empty() &&
            EntityPool::mask_has_organ(pool_.organ_mask[i], OrganType::Grip)) {
            const BodyBlueprint& bp = pool_.blueprint[i];
            const BodyState& b = pool_.body[i];
            uint32_t grip_k = kMaxBodySegments;
            for (uint32_t k = 0; k < bp.count; ++k) {
                if (b.is_segment_grown(k) && bp.segments[k].type == OrganType::Grip) {
                    grip_k = k;
                    break;
                }
            }
            if (grip_k < kMaxBodySegments) {
                const Quat q_c = Quat::from_euler_yxz(pool_.yaw[i], pool_.pitch[i], pool_.roll[i]);
                const Vec3 tip_w = Vec3{pool_.x[i], pool_.y[i], pool_.z[i]} + q_c.rotate_vec(b.poses[grip_k].local_tip);
                const float seg_r = segment_bounding_radius(bp.segments[grip_k]);
                const float max_haul = pool_.mass[i] * 0.85f + 0.60f;
                const uint8_t all_kinds = (1U << 0) | (1U << 1) | (1U << 2);
                const WorldObjectQueryResult nq = world_objects_.find_nearest(
                    tip_w.x, tip_w.y, tip_w.z, pool_.yaw[i],
                    seg_r + 10.0f, all_kinds, true, config_
                );
                if (nq.index < world_objects_.count() &&
                    (world_objects_.flags[nq.index] & kWorldObjectFlagCarried) == 0U &&
                    world_objects_.biomass[nq.index] <= max_haul) {
                    const float reach = seg_r + world_objects_.radius[nq.index] + 6.0f;
                    if (nq.distance <= reach) {
                        const WorldObjectHandle oh = world_objects_.handle_at(nq.index);
                        pool_.latch_type[i] = LatchType::CarryObject;
                        pool_.latch_local_cell[i] = static_cast<uint8_t>(grip_k);
                        pool_.carried_object_handle[i] = oh;
                        pool_.latch_anchor_x[i] = world_objects_.x[nq.index];
                        pool_.latch_anchor_y[i] = world_objects_.y[nq.index];
                        pool_.latch_anchor_z[i] = world_objects_.z[nq.index];
                        world_objects_.carrier_handle[nq.index] = pool_.handle_at(i);
                        world_objects_.flags[nq.index] = static_cast<uint8_t>(
                            world_objects_.flags[nq.index] | kWorldObjectFlagCarried
                        );
                    }
                }
            }
        }

        // 1C. Strictly matter-conserving FoodCache hoarding near shelter/nests.
        const PhysiologyTraits& tr = pool_.traits[i];
        const bool want_cache = config_.enable_ecology &&
            ((act.share_care > 0.55f && carry_cmd > 0.45f) ||
             (tr.parental_care >= 0.45f && pool_.sensed_shelter[i] >= 0.30f &&
              pool_.energy[i] > 0.78f * pool_.max_energy[i])) &&
            ((tick_ + pool_.id[i]) % 90ULL == 0ULL);
        if (want_cache) {
            const float surplus_b = pool_.biomass[i] - pool_.body[i].living_biomass;
            if (surplus_b >= 0.45f) {
                const float drop_b = 0.20f;
                const uint8_t cache_mask = static_cast<uint8_t>(1U << static_cast<uint8_t>(ObjectKind::FoodCache));
                const WorldObjectQueryResult cq = world_objects_.find_nearest(
                    pool_.x[i], pool_.y[i], pool_.z[i], pool_.yaw[i], 20.0f, cache_mask, true, config_
                );
                if (cq.index < world_objects_.count() && world_objects_.biomass[cq.index] < 2.0f) {
                    pool_.biomass[i] -= drop_b;
                    world_objects_.biomass[cq.index] += drop_b;
                    world_objects_.energy[cq.index] += drop_b * config_.energy_per_plant * 1.25f;
                    world_objects_.radius[cq.index] = std::clamp(
                        1.4f + std::sqrt(world_objects_.biomass[cq.index]) * 1.2f, 1.4f, 4.5f
                    );
                    world_objects_.age_ticks[cq.index] = 0U;
                } else if (!world_objects_.full()) {
                    const float tz = fields_.sample_height(pool_.x[i], pool_.y[i]);
                    WorldObjectDesc cd{};
                    cd.kind = ObjectKind::FoodCache;
                    cd.x = pool_.x[i];
                    cd.y = pool_.y[i];
                    cd.z = std::max(tz + 1.0f, pool_.z[i]);
                    cd.radius = std::clamp(1.4f + std::sqrt(drop_b) * 1.2f, 1.4f, 4.5f);
                    cd.biomass = drop_b;
                    cd.energy = drop_b * config_.energy_per_plant * 1.25f;
                    cd.color_r = 0.62f;
                    cd.color_g = 0.54f;
                    cd.color_b = 0.24f;
                    cd.species_id = pool_.species_id[i];
                    cd.family_id = pool_.family_id[i];
                    cd.group_id = pool_.group_id[i];
                    cd.max_age_ticks = 9600U;
                    if (world_objects_.spawn(cd, nullptr).is_valid()) {
                        pool_.biomass[i] -= drop_b;
                    }
                }
            }
        }
    }

    // 2. Step all WorldObjects in reverse dense order (drift, decay, egg incubation/brooding/hatching).
    const uint32_t obj_count = world_objects_.count();
    const float inv_egg_ticks = 1.0f / static_cast<float>(std::max(1U, config_.egg_incubation_ticks));
    const float ground_damp = std::exp(-4.0f * dt);
    const float water_damp = std::exp(-1.8f * dt);

    for (uint32_t rev = obj_count; rev > 0U; --rev) {
        const uint32_t o = rev - 1U;
        ++world_objects_.age_ticks[o];

        // Validate carrier link defensively.
        if ((world_objects_.flags[o] & kWorldObjectFlagCarried) != 0U) {
            const uint32_t cd = pool_.resolve_dense(world_objects_.carrier_handle[o]);
            if (cd == EntityHandle::kInvalidSlot || cd >= active_entity_count ||
                pool_.latch_type[cd] != LatchType::CarryObject ||
                pool_.carried_object_handle[cd] != world_objects_.handle_at(o)) {
                world_objects_.carrier_handle[o] = kInvalidHandle;
                world_objects_.flags[o] = static_cast<uint8_t>(world_objects_.flags[o] & ~kWorldObjectFlagCarried);
            }
        }

        const bool is_carried = (world_objects_.flags[o] & kWorldObjectFlagCarried) != 0U;
        const ObjectKind okind = static_cast<ObjectKind>(world_objects_.kind[o]);

        // Uncarried object drift & settling physics.
        if (!is_carried) {
            float ox = world_objects_.x[o];
            float oy = world_objects_.y[o];
            float oz = world_objects_.z[o];
            float ovx = world_objects_.vx[o];
            float ovy = world_objects_.vy[o];
            float ovz = world_objects_.vz[o];
            const float orad = world_objects_.radius[o];

            const float terr_z = fields_.sample_height(ox, oy);
            const float rest_z = terr_z + orad * 0.55f;
            const bool underwater = (oz < sea_z);

            if (underwater) {
                const Vec2 flow = fields_.sample_flow(ox, oy);
                const float flow_c = (okind == ObjectKind::Carcass) ? 0.45f : 0.14f;
                ovx += (flow.x * flow_c - ovx) * std::min(1.0f, 1.5f * dt);
                ovy += (flow.y * flow_c - ovy) * std::min(1.0f, 1.5f * dt);
                if (oz > rest_z) {
                    ovz -= 8.0f * dt;
                }
                ovx *= water_damp;
                ovy *= water_damp;
                ovz *= water_damp;
            } else {
                ovx *= ground_damp;
                ovy *= ground_damp;
                if (oz > rest_z) {
                    ovz -= config_.gravity * 0.5f * dt;
                }
            }

            const float nx_raw = ox + ovx * dt;
            const float ny_raw = oy + ovy * dt;
            float nx = apply_topology_coord(nx_raw, world_w, topo);
            float ny = apply_topology_coord(ny_raw, world_h, topo);
            if (bounded) {
                nx = std::clamp(nx, orad, std::max(orad, world_w - orad));
                ny = std::clamp(ny, orad, std::max(orad, world_h - orad));
            }
            if (fields_.is_rock_at(nx, ny)) {
                nx = ox;
                ny = oy;
                ovx = 0.0f;
                ovy = 0.0f;
            }
            const float new_terr_z = fields_.sample_height(nx, ny);
            const float new_rest_z = new_terr_z + orad * 0.55f;
            float nz = oz + ovz * dt;
            if (nz <= new_rest_z) {
                nz = new_rest_z;
                ovz = 0.0f;
            }
            world_objects_.x[o] = nx;
            world_objects_.y[o] = ny;
            world_objects_.z[o] = nz;
            world_objects_.vx[o] = ovx;
            world_objects_.vy[o] = ovy;
            world_objects_.vz[o] = ovz;
        }

        const float ox = world_objects_.x[o];
        const float oy = world_objects_.y[o];
        const float shelter = fields_.sample_shelter(ox, oy);
        if (shelter >= 0.25f) {
            world_objects_.flags[o] = static_cast<uint8_t>(world_objects_.flags[o] | kWorldObjectFlagSheltered);
        } else {
            world_objects_.flags[o] = static_cast<uint8_t>(world_objects_.flags[o] & ~kWorldObjectFlagSheltered);
        }

        auto release_if_carried = [&]() noexcept {
            if ((world_objects_.flags[o] & kWorldObjectFlagCarried) != 0U) {
                const uint32_t cd = pool_.resolve_dense(world_objects_.carrier_handle[o]);
                if (cd != EntityHandle::kInvalidSlot && cd < active_entity_count) {
                    pool_.latch_type[cd] = LatchType::None;
                    pool_.carried_object_handle[cd] = kInvalidObjectHandle;
                }
                world_objects_.carrier_handle[o] = kInvalidHandle;
                world_objects_.flags[o] = static_cast<uint8_t>(world_objects_.flags[o] & ~kWorldObjectFlagCarried);
            }
        };

        if (okind == ObjectKind::Carcass || okind == ObjectKind::FoodCache) {
            if (config_.enable_ecology && config_.carcass_decay_rate > 0.0f && world_objects_.biomass[o] > 0.0f) {
                const float temp = fields_.sample_temperature(ox, oy);
                const float warmth = std::clamp(0.65f + 0.025f * (temp - 10.0f), 0.35f, 1.50f);
                const float base_r = (okind == ObjectKind::Carcass)
                    ? (config_.carcass_decay_rate * warmth)
                    : (config_.carcass_decay_rate * 0.22f * warmth);
                const float decayed = std::min(world_objects_.biomass[o], world_objects_.biomass[o] * base_r * dt);
                if (decayed > 0.0f) {
                    world_objects_.biomass[o] = std::max(0.0f, world_objects_.biomass[o] - decayed);
                    const float to_detr = decayed * 0.70f;
                    const float to_nutr = decayed - to_detr;
                    (void)fields_.deposit_detritus(ox, oy, to_detr);
                    (void)fields_.deposit_nutrient(ox, oy, to_nutr);
                }
            }
            const float rem_b = world_objects_.biomass[o];
            world_objects_.radius[o] = (okind == ObjectKind::Carcass)
                ? std::clamp(1.2f + std::sqrt(std::max(0.0f, rem_b)) * 1.45f, 1.2f, 7.5f)
                : std::clamp(1.2f + std::sqrt(std::max(0.0f, rem_b)) * 1.20f, 1.2f, 4.5f);

            if (rem_b <= 0.01f || world_objects_.age_ticks[o] >= world_objects_.max_age_ticks[o]) {
                release_if_carried();
                if (rem_b > 0.0f) {
                    (void)fields_.deposit_detritus(ox, oy, rem_b);
                    world_objects_.biomass[o] = 0.0f;
                }
                world_objects_.despawn_dense(o);
            }
        } else if (okind == ObjectKind::Egg) {
            const float rem_b = world_objects_.biomass[o];
            if (rem_b < 0.12f || world_objects_.age_ticks[o] >= world_objects_.max_age_ticks[o] ||
                (world_objects_.flags[o] & kWorldObjectFlagHasGenome) == 0U) {
                release_if_carried();
                if (rem_b > 0.0f) {
                    (void)fields_.deposit_detritus(ox, oy, rem_b);
                    world_objects_.biomass[o] = 0.0f;
                }
                world_objects_.despawn_dense(o);
                continue;
            }

            // Check brooding by living parent (or caring kin carrier).
            bool brooded = false;
            const uint32_t pd = pool_.resolve_dense(world_objects_.parent_handle[o]);
            if (pd != EntityHandle::kInvalidSlot && pd < active_entity_count &&
                (pool_.flags[pd] & (kEntityFlagPendingDeath | kEntityFlagDormant)) == 0U) {
                const float bdx = shortest_delta(ox, pool_.x[pd], world_w, topo);
                const float bdy = shortest_delta(oy, pool_.y[pd], world_h, topo);
                const float bdz = pool_.z[pd] - world_objects_.z[o];
                const float brood_r = pool_.radius[pd] + world_objects_.radius[o] + 22.0f;
                if (bdx * bdx + bdy * bdy + bdz * bdz <= brood_r * brood_r) {
                    brooded = true;
                }
            }
            if (!brooded && is_carried) {
                const uint32_t cd = pool_.resolve_dense(world_objects_.carrier_handle[o]);
                if (cd != EntityHandle::kInvalidSlot && cd < active_entity_count &&
                    pool_.species_id[cd] == world_objects_.species_id[o]) {
                    brooded = true;
                }
            }
            if (brooded) {
                world_objects_.flags[o] = static_cast<uint8_t>(world_objects_.flags[o] | kWorldObjectFlagBrooded);
            } else {
                world_objects_.flags[o] = static_cast<uint8_t>(world_objects_.flags[o] & ~kWorldObjectFlagBrooded);
            }

            const float temp = fields_.sample_temperature(ox, oy);
            const float pref_t = world_objects_.egg_genome[o].traits.temp_preference;
            const float warmth = 0.65f + 0.55f * std::clamp(1.0f - std::abs(temp - pref_t) / 25.0f, 0.0f, 1.0f);
            const float shelter_boost = 1.0f + 0.35f * shelter;
            const float brood_boost = brooded ? 1.85f : 1.0f;
            world_objects_.incubation_progress[o] += inv_egg_ticks * warmth * shelter_boost * brood_boost;

            if (world_objects_.incubation_progress[o] >= 1.0f) {
                release_if_carried();
                const Genome& eg = world_objects_.egg_genome[o];
                PendingBirth pb{};
                pb.kind = static_cast<BirthKind>(world_objects_.birth_kind[o]);
                pb.parent_species_id = world_objects_.species_id[o];
                pb.mutation_events = world_objects_.mutation_events[o];
                pb.lay_as_egg = false;
                pb.from_egg = true;
                pb.desc.x = ox;
                pb.desc.y = oy;
                pb.desc.z = world_objects_.z[o];
                pb.desc.yaw = wrap_angle(static_cast<float>(world_objects_.id[o] & 0xFFU) * 0.02454369f - kPi);
                pb.desc.species_id = world_objects_.species_id[o];
                pb.desc.flags = kEntityFlagAlive;
                pb.desc.use_blueprint = true;
                pb.desc.blueprint = eg.blueprint;
                pb.desc.use_brain = true;
                pb.desc.brain = eg.brain;
                pb.desc.generation = world_objects_.generation[o];
                pb.desc.initial_grown_segments = 1U;
                pb.desc.drag_scale = config_.linear_drag;
                pb.desc.traits = eg.traits;
                pb.desc.use_traits_color = true;
                pb.desc.parent_id = world_objects_.parent_id[o];
                pb.desc.sex = static_cast<BiologicalSex>(world_objects_.sex[o]);
                pb.desc.energy = std::max(2.0f, world_objects_.energy[o]);
                pb.desc.biomass = rem_b;
                if (config_.enable_social && world_objects_.family_id[o] != 0U) {
                    pb.desc.family_id = world_objects_.family_id[o];
                    pb.desc.group_id = world_objects_.group_id[o];
                    const uint32_t ph_d = pool_.resolve_dense(world_objects_.parent_handle[o]);
                    if (ph_d != EntityHandle::kInvalidSlot && ph_d < active_entity_count &&
                        (pool_.flags[ph_d] & kEntityFlagPendingDeath) == 0U) {
                        pb.desc.family_parent = world_objects_.parent_handle[o];
                        pb.desc.social_role = SocialRole::Juvenile;
                    }
                }
                pending_births_.push_back(pb);
                world_objects_.biomass[o] = 0.0f;
                world_objects_.despawn_dense(o);
            }
        }
    }
}

void Simulation::update_social_groups() noexcept {
    const uint32_t count = pool_.count();
    if (count == 0U || !config_.enable_social) {
        return;
    }

    // 1. Refresh dominance scores for all living entities and build canonical ascending entity-ID order.
    social_id_order_.resize(count);
    if (count >= 512U) {
        thread_pool_.parallel_for(0, count, 256, [&](size_t b0, size_t b1) {
            for (size_t iu = b0; iu < b1; ++iu) {
                const uint32_t i = static_cast<uint32_t>(iu);
                pool_.dominance_score[i] = compute_entity_dominance(i);
                social_id_order_[i] = i;
            }
        });
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            pool_.dominance_score[i] = compute_entity_dominance(i);
            social_id_order_[i] = i;
        }
    }
    std::sort(social_id_order_.begin(), social_id_order_.end(), [&](uint32_t a, uint32_t b) noexcept {
        return pool_.id[a] < pool_.id[b];
    });

    // Helper: collect sorted unique active group IDs and their sizes into pre-allocated scratch buffers.
    auto rebuild_group_size_table = [&]() noexcept {
        social_group_ids_.clear();
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t g = pool_.group_id[i];
            if (g != 0U) {
                social_group_ids_.push_back(g);
            }
        }
        std::sort(social_group_ids_.begin(), social_group_ids_.end());
        social_group_ids_.erase(
            std::unique(social_group_ids_.begin(), social_group_ids_.end()),
            social_group_ids_.end()
        );
        const size_t ng = social_group_ids_.size();
        social_group_sizes_.assign(ng, 0U);
        social_group_alpha_dom_.assign(ng, -1.0f);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t g = pool_.group_id[i];
            if (g == 0U) {
                continue;
            }
            const auto it = std::lower_bound(social_group_ids_.begin(), social_group_ids_.end(), g);
            if (it != social_group_ids_.end() && *it == g) {
                const size_t idx = static_cast<size_t>(it - social_group_ids_.begin());
                ++social_group_sizes_[idx];
                if (pool_.dominance_score[i] > social_group_alpha_dom_[idx]) {
                    social_group_alpha_dom_[idx] = pool_.dominance_score[i];
                }
            }
        }
    };

    auto find_group_slot = [&](uint32_t gid) noexcept -> size_t {
        if (gid == 0U) {
            return social_group_ids_.size();
        }
        const auto it = std::lower_bound(social_group_ids_.begin(), social_group_ids_.end(), gid);
        if (it != social_group_ids_.end() && *it == gid) {
            return static_cast<size_t>(it - social_group_ids_.begin());
        }
        return social_group_ids_.size();
    };

    rebuild_group_size_table();

    const float social_r = config_.social_radius;
    const float social_r_sq = social_r * social_r;
    const float keep_r = 1.25f * social_r;
    const float keep_r_sq = keep_r * keep_r;
    const uint32_t max_grp = std::max(2U, config_.max_group_size);
    const uint32_t step_inc = std::max(1U, config_.social_update_interval_ticks);
    const float* xs = pool_.x.data();
    const float* ys = pool_.y.data();
    const float* radii = pool_.radius.data();

    // 2. Canonical-order group join, split, and isolation dissolution.
    for (uint32_t ord = 0; ord < count; ++ord) {
        const uint32_t i = social_id_order_[ord];
        const uint8_t fl = pool_.flags[i];
        const bool ineligible =
            ((fl & (kEntityFlagSpore | kEntityFlagDormant | kEntityFlagPendingDeath)) != 0U) ||
            (pool_.traits[i].sociability < 0.28f);
        if (ineligible) {
            if (pool_.social_role[i] != SocialRole::Juvenile) {
                const uint32_t old_g = pool_.group_id[i];
                if (old_g != 0U) {
                    const size_t slot = find_group_slot(old_g);
                    if (slot < social_group_sizes_.size() && social_group_sizes_[slot] > 0U) {
                        --social_group_sizes_[slot];
                    }
                }
                pool_.group_id[i] = 0U;
                pool_.group_alpha[i] = kInvalidHandle;
                pool_.group_size_cached[i] = 0U;
                pool_.social_role[i] = SocialRole::Solitary;
                pool_.isolation_ticks[i] = 0U;
            }
            continue;
        }

        // Preserve isolation for manual-control entities unless explicitly pre-assigned a group.
        if ((fl & kEntityFlagManualControl) != 0U && pool_.group_id[i] == 0U) {
            continue;
        }

        // Bonded juveniles inherit their living parent's group automatically.
        if (pool_.social_role[i] == SocialRole::Juvenile) {
            const uint32_t p = pool_.resolve_dense(pool_.family_parent[i]);
            if (p != EntityHandle::kInvalidSlot && p < count && pool_.group_id[p] != 0U) {
                const uint32_t old_g = pool_.group_id[i];
                const uint32_t new_g = pool_.group_id[p];
                if (old_g != new_g) {
                    if (old_g != 0U) {
                        const size_t os = find_group_slot(old_g);
                        if (os < social_group_sizes_.size() && social_group_sizes_[os] > 0U) {
                            --social_group_sizes_[os];
                        }
                    }
                    pool_.group_id[i] = new_g;
                    const size_t ns = find_group_slot(new_g);
                    if (ns < social_group_sizes_.size()) {
                        ++social_group_sizes_[ns];
                    }
                }
                pool_.isolation_ticks[i] = 0U;
                continue;
            }
        }

        const uint32_t my_gid = pool_.group_id[i];
        const uint32_t my_sid = pool_.species_id[i];
        bool near_my_group = false;
        uint32_t best_join_gid = 0U;
        float best_join_dom = -1.0f;
        uint32_t best_solo = EntityHandle::kInvalidSlot;
        float best_solo_dist_sq = std::numeric_limits<float>::infinity();

        if (social_r > 0.0f) {
            spatial_hash_.query_circle(
                xs[i], ys[i], keep_r, xs, ys, radii, true,
                [&](uint32_t j, float /*dx*/, float /*dy*/, float dist_sq) {
                    if (j == i || j >= count) {
                        return;
                    }
                    if (pool_.species_id[j] != my_sid || pool_.traits[j].sociability < 0.28f) {
                        return;
                    }
                    if ((pool_.flags[j] & (kEntityFlagSpore | kEntityFlagDormant | kEntityFlagPendingDeath)) != 0U) {
                        return;
                    }
                    if ((pool_.flags[j] & kEntityFlagManualControl) != 0U && pool_.group_id[j] == 0U) {
                        return;
                    }
                    const uint32_t j_gid = pool_.group_id[j];
                    if (my_gid != 0U && j_gid == my_gid && dist_sq <= keep_r_sq) {
                        near_my_group = true;
                    }
                    if (dist_sq > social_r_sq) {
                        return;
                    }
                    if (j_gid != 0U && j_gid != my_gid) {
                        const size_t slot = find_group_slot(j_gid);
                        if (slot < social_group_sizes_.size() && social_group_sizes_[slot] < max_grp) {
                            const float gdom = social_group_alpha_dom_[slot];
                            if (gdom > best_join_dom ||
                                (gdom == best_join_dom && (best_join_gid == 0U || j_gid < best_join_gid))) {
                                best_join_dom = gdom;
                                best_join_gid = j_gid;
                            }
                        }
                    } else if (j_gid == 0U) {
                        if (dist_sq < best_solo_dist_sq ||
                            (dist_sq == best_solo_dist_sq &&
                             (best_solo == EntityHandle::kInvalidSlot || pool_.id[j] < pool_.id[best_solo]))) {
                            best_solo_dist_sq = dist_sq;
                            best_solo = j;
                        }
                    }
                }
            );
        }

        if (my_gid != 0U) {
            const size_t my_slot = find_group_slot(my_gid);
            const uint32_t my_sz = (my_slot < social_group_sizes_.size()) ? social_group_sizes_[my_slot] : 0U;
            if (near_my_group && my_sz >= 2U) {
                pool_.isolation_ticks[i] = 0U;
            } else {
                const uint32_t iso = std::min<uint32_t>(65000U, static_cast<uint32_t>(pool_.isolation_ticks[i]) + step_inc);
                pool_.isolation_ticks[i] = static_cast<uint16_t>(iso);
                const uint32_t dissolve_lim = (my_sz <= 1U) ? 60U : 120U;
                if (iso >= dissolve_lim) {
                    if (my_slot < social_group_sizes_.size() && social_group_sizes_[my_slot] > 0U) {
                        --social_group_sizes_[my_slot];
                    }
                    pool_.group_id[i] = 0U;
                    pool_.isolation_ticks[i] = 0U;
                }
            }
        }

        if (pool_.group_id[i] == 0U) {
            if (best_join_gid != 0U) {
                const size_t slot = find_group_slot(best_join_gid);
                if (slot < social_group_sizes_.size() && social_group_sizes_[slot] < max_grp) {
                    pool_.group_id[i] = best_join_gid;
                    ++social_group_sizes_[slot];
                    if (pool_.dominance_score[i] > social_group_alpha_dom_[slot]) {
                        social_group_alpha_dom_[slot] = pool_.dominance_score[i];
                    }
                    pool_.isolation_ticks[i] = 0U;
                }
            } else if (best_solo != EntityHandle::kInvalidSlot && pool_.group_id[best_solo] == 0U) {
                if (next_group_id_ == 0U) {
                    next_group_id_ = 1U;
                }
                const uint32_t new_gid = next_group_id_++;
                if (next_group_id_ == 0U) {
                    next_group_id_ = 1U;
                }
                pool_.group_id[i] = new_gid;
                pool_.group_id[best_solo] = new_gid;
                pool_.isolation_ticks[i] = 0U;
                pool_.isolation_ticks[best_solo] = 0U;
                // Keep social_group_ids_ sorted (if next_group_id_ ever wrapped, insert cleanly).
                if (social_group_ids_.empty() || new_gid > social_group_ids_.back()) {
                    social_group_ids_.push_back(new_gid);
                    social_group_sizes_.push_back(2U);
                    social_group_alpha_dom_.push_back(
                        std::max(pool_.dominance_score[i], pool_.dominance_score[best_solo])
                    );
                } else {
                    rebuild_group_size_table();
                }
            }
        }
    }

    // 3. Recompute final group tables & elect deterministic Alpha per active group.
    rebuild_group_size_table();
    const size_t ng = social_group_ids_.size();
    social_group_dim_sum_.assign(ng, 0.0f);
    social_group_has_male_.assign(ng, 0U);
    social_group_alpha_dense_.assign(ng, EntityHandle::kInvalidSlot);
    social_group_alpha_dom_.assign(ng, -1.0f);

    // Pass A: aggregate sexual_dimorphism and check mature male presence.
    for (uint32_t ord = 0; ord < count; ++ord) {
        const uint32_t i = social_id_order_[ord];
        const uint32_t g = pool_.group_id[i];
        if (g == 0U) {
            continue;
        }
        const size_t slot = find_group_slot(g);
        if (slot >= ng) {
            continue;
        }
        social_group_dim_sum_[slot] += pool_.traits[i].sexual_dimorphism;
        if (pool_.social_role[i] != SocialRole::Juvenile &&
            pool_.sex[i] == BiologicalSex::Male &&
            pool_.traits[i].dominance_drive >= 0.25f) {
            social_group_has_male_[slot] = 1U;
        }
    }

    // Pass B: elect single Alpha per group (size >= 2), tie-broken by lowest entity ID (canonical order).
    for (uint32_t ord = 0; ord < count; ++ord) {
        const uint32_t i = social_id_order_[ord];
        const uint32_t g = pool_.group_id[i];
        if (g == 0U || pool_.social_role[i] == SocialRole::Juvenile ||
            pool_.traits[i].dominance_drive < 0.25f) {
            continue;
        }
        const size_t slot = find_group_slot(g);
        if (slot >= ng || social_group_sizes_[slot] < 2U) {
            continue;
        }
        const float mean_dim = social_group_dim_sum_[slot] / static_cast<float>(social_group_sizes_[slot]);
        if (mean_dim >= 0.40f && social_group_has_male_[slot] != 0U && pool_.sex[i] != BiologicalSex::Male) {
            continue;
        }
        const float dom = pool_.dominance_score[i];
        if (social_group_alpha_dense_[slot] == EntityHandle::kInvalidSlot || dom > social_group_alpha_dom_[slot]) {
            social_group_alpha_dense_[slot] = i;
            social_group_alpha_dom_[slot] = dom;
        }
    }

    // Pass C: assign roles, cached group sizes, and group_alpha handles.
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t g = pool_.group_id[i];
        if (g == 0U) {
            pool_.group_alpha[i] = kInvalidHandle;
            pool_.group_size_cached[i] = 0U;
            if (pool_.social_role[i] != SocialRole::Juvenile) {
                pool_.social_role[i] = SocialRole::Solitary;
            }
            continue;
        }
        const size_t slot = find_group_slot(g);
        if (slot >= ng) {
            pool_.group_alpha[i] = kInvalidHandle;
            pool_.group_size_cached[i] = 0U;
            continue;
        }
        const uint32_t gsz = social_group_sizes_[slot];
        pool_.group_size_cached[i] = static_cast<uint16_t>(std::min<uint32_t>(gsz, 65535U));
        const uint32_t alpha_d = social_group_alpha_dense_[slot];
        pool_.group_alpha[i] = (alpha_d != EntityHandle::kInvalidSlot) ? pool_.handle_at(alpha_d) : kInvalidHandle;
        if (pool_.social_role[i] == SocialRole::Juvenile) {
            continue;
        }
        if (alpha_d == i && gsz >= 2U) {
            pool_.social_role[i] = SocialRole::Alpha;
        } else if (pool_.traits[i].diet >= 0.55f && pool_.traits[i].pack_coordination >= 0.35f) {
            pool_.social_role[i] = SocialRole::Hunter;
        } else {
            pool_.social_role[i] = SocialRole::Follower;
        }
    }
}

void Simulation::run_abiogenesis_floor() {
    if (!config_.enable_ecology || config_.abiogenesis_floor == 0U) {
        return;
    }
    if (pool_.count() >= config_.abiogenesis_floor || pool_.full()) {
        return;
    }
    if ((tick_ % config_.abiogenesis_interval_ticks) != 0U) {
        return;
    }

    const uint32_t deficit_pop = config_.abiogenesis_floor - pool_.count();
    const uint32_t cap_left = pool_.capacity() - pool_.count();
    const uint32_t to_spawn = std::min({config_.abiogenesis_batch, deficit_pop, cap_left});
    if (to_spawn == 0U) {
        return;
    }

    const auto& rocks = fields_.rock_mask();
    const auto& sun_arr = fields_.sunlight();
    const auto& nutr_arr = fields_.dissolved_nutrient();
    const auto& detr_arr = fields_.detritus();
    const auto& plant_arr = fields_.plant_biomass();
    const uint32_t gw = fields_.width();
    const uint32_t cell_cnt = fields_.cell_count();
    if (cell_cnt == 0U) {
        return;
    }

    Rng abio_rng(derive_seed(config_.seed, tick_, 0xAB106E45ULL));

    for (uint32_t s = 0; s < to_spawn; ++s) {
        // Minimal 2-segment primordial seed: autotroph (Core + Photosynthesizer) or grazer (Core + Mouth).
        const bool make_auto = abio_rng.chance(0.6f);
        BodyBlueprint bp{};
        bp.count = 2;
        bp.segments[0] = sanitize_segment(SegmentGene{}, true);
        SegmentGene child_seg{};
        child_seg.parent_idx = 0;
        child_seg.type = make_auto ? OrganType::Photosynthesizer : OrganType::Mouth;
        child_seg.attach_u = 1.0f;
        child_seg.length = 3.2f;
        child_seg.radius_x = 1.6f;
        child_seg.radius_y = make_auto ? 0.55f : 1.2f;
        bp.segments[1] = child_seg;
        bp = sanitize_blueprint(bp);

        const float seed_bio = organ_spec(OrganType::Core).biomass_cost;

        // Sample candidate grid cells to pick a sunlit, matter-rich passable zone.
        // Prefer dissolved nutrient, falling back to detritus + plant_biomass so mature worlds never deadlock.
        uint32_t best_cell = cell_cnt;
        float best_score = -1.0f;
        for (int attempt = 0; attempt < 32; ++attempt) {
            const uint32_t idx = abio_rng.range_u32(cell_cnt);
            if (rocks[idx] != 0U) {
                continue;
            }
            const float avail = nutr_arr[idx] + detr_arr[idx] + plant_arr[idx];
            if (avail < seed_bio) {
                continue;
            }
            const float weighted = nutr_arr[idx] + 0.5f * detr_arr[idx] + 0.25f * plant_arr[idx];
            const float score = (0.15f + sun_arr[idx]) * weighted;
            if (score > best_score) {
                best_score = score;
                best_cell = idx;
            }
        }
        if (best_cell >= cell_cnt) {
            break;
        }

        const uint32_t gx = best_cell % gw;
        const uint32_t gy = best_cell / gw;
        const float px = (static_cast<float>(gx) + abio_rng.uniform_f32(0.2f, 0.8f)) * fields_.cell_width();
        const float py = (static_cast<float>(gy) + abio_rng.uniform_f32(0.2f, 0.8f)) * fields_.cell_height();
        if (fields_.is_rock_at(px, py)) {
            continue;
        }

        // Strictly conserve matter: draw seed biomass from dissolved nutrient, then detritus, then plant.
        float drawn_bio = fields_.consume_nutrient(px, py, seed_bio);
        if (drawn_bio < seed_bio - 1e-6f) {
            drawn_bio += fields_.consume_detritus(px, py, seed_bio - drawn_bio);
        }
        if (drawn_bio < seed_bio - 1e-6f) {
            drawn_bio += fields_.graze_plant(px, py, seed_bio - drawn_bio);
        }
        if (drawn_bio <= 1e-6f) {
            continue;
        }

        const float wdepth_abio = fields_.sample_effective_water_depth(px, py);
        PhysiologyTraits tr{};
        tr.diet = make_auto ? 0.0f : 0.12f;
        tr.toxin_resistance = abio_rng.uniform_f32(0.05f, 0.25f);
        tr.temp_preference = fields_.sample_temperature(px, py);
        if (config_.start_origin == StartOrigin::AquaticOrigin || wdepth_abio > 2.0f) {
            tr.aquatic_terrestrial = 0.15f;
        } else if (wdepth_abio < -2.0f) {
            tr.aquatic_terrestrial = 0.85f;
        } else {
            tr.aquatic_terrestrial = 0.50f;
        }
        tr.base_r = make_auto ? 0.20f : 0.35f;
        tr.base_g = make_auto ? 0.82f : 0.78f;
        tr.base_b = make_auto ? 0.32f : 0.62f;
        tr.repro_energy_ratio = 0.76f;
        tr.offspring_energy_share = 0.42f;
        tr.mating_preference = 0.50f;
        tr.mutation_rate = abio_rng.uniform_f32(0.06f, 0.14f);

        BrainGenome seed_brain = make_aquatic_origin_seed_brain();
        Genome g{bp, tr, seed_brain};
        sanitize_genome(g);

        EntitySpawnDesc desc{};
        desc.x = px;
        desc.y = py;
        const float abio_terr_z = fields_.sample_height(px, py);
        desc.z = (wdepth_abio > 6.0f && !make_auto)
            ? (abio_terr_z + 0.5f * wdepth_abio)
            : abio_terr_z;
        desc.yaw = abio_rng.uniform_f32(-kPi, kPi);
        desc.species_id = 0U; // Register fresh founder clade.
        desc.flags = kEntityFlagAlive;
        desc.use_blueprint = true;
        desc.blueprint = g.blueprint;
        desc.use_brain = true;
        desc.brain = g.brain;
        desc.generation = 0U;
        desc.initial_grown_segments = 1U;
        desc.drag_scale = config_.linear_drag;
        desc.traits = g.traits;
        desc.use_traits_color = true;
        desc.initial_energy_ratio = 0.50f;
        desc.biomass = drawn_bio;

        const EntityHandle h = spawn_entity(desc);
        if (h.is_valid()) {
            ++total_abiogenesis_spawns_;
        } else {
            (void)fields_.deposit_detritus(px, py, drawn_bio);
        }
    }
}

SimStats Simulation::compute_stats() const noexcept {
    SimStats stats{};
    stats.tick = tick_;
    stats.alive_entities = pool_.count();
    stats.extant_species = phylogeny_.extant_species_count();
    stats.total_species = phylogeny_.total_species_count();
    stats.extinct_species = phylogeny_.extinct_species_count();
    stats.total_spawns = total_spawns_;
    stats.total_deaths = total_deaths_;
    stats.total_spores_launched = total_spores_launched_;
    stats.total_asexual_births = total_asexual_births_;
    stats.total_sexual_births = total_sexual_births_;
    stats.total_abiogenesis_spawns = total_abiogenesis_spawns_;
    stats.total_mutations = total_mutations_;
    stats.total_cells_grown = total_cells_grown_;
    stats.total_cells_severed = total_cells_severed_;
    stats.total_dominance_contests = total_dominance_contests_;
    stats.total_pack_kills = total_pack_kills_;
    stats.total_parental_feeds = total_parental_feeds_;
    stats.active_acoustic_events = acoustics_.count();
    stats.active_world_effects = world_effects_.count();
    stats.total_courtship_matings = total_courtship_matings_;
    stats.total_symbiotic_cleanings = total_symbiotic_cleanings_;
    stats.total_cultural_imitations = total_cultural_imitations_;

    const MatterSummary matter = fields_.compute_matter_summary();
    stats.dissolved_nutrient = matter.dissolved_nutrient;
    stats.plant_biomass = matter.plant_biomass;
    stats.detritus = matter.detritus;

    double entity_bio = 0.0;
    double energy_sum = 0.0;
    double genome_len_sum = 0.0;
    double mut_rate_sum = 0.0;
    double diet_sum = 0.0;
    double tox_res_sum = 0.0;
    double temp_pref_sum = 0.0;
    double mating_pref_sum = 0.0;
    double oxy_sum = 0.0;
    double hyd_sum = 0.0;
    double aq_terr_sum = 0.0;
    double soc_sum = 0.0;
    double dom_sum = 0.0;
    double care_sum = 0.0;
    double pack_sum = 0.0;
    double dim_sum = 0.0;
    double plastic_delta_sum = 0.0;
    double mate_sel_sum = 0.0;
    double court_score_sum = 0.0;
    std::vector<uint32_t> seen_groups;
    seen_groups.reserve(pool_.count());
    for (uint32_t i = 0; i < pool_.count(); ++i) {
        entity_bio += static_cast<double>(pool_.biomass[i]);
        energy_sum += static_cast<double>(pool_.energy[i]);
        genome_len_sum += static_cast<double>(pool_.brain[i].synapse_count);
        const PhysiologyTraits& tr = pool_.traits[i];
        mut_rate_sum += static_cast<double>(tr.mutation_rate);
        diet_sum += static_cast<double>(tr.diet);
        tox_res_sum += static_cast<double>(tr.toxin_resistance);
        temp_pref_sum += static_cast<double>(tr.temp_preference);
        mating_pref_sum += static_cast<double>(tr.mating_preference);
        oxy_sum += static_cast<double>(pool_.oxygen[i]);
        hyd_sum += static_cast<double>(pool_.hydration[i]);
        aq_terr_sum += static_cast<double>(tr.aquatic_terrestrial);
        soc_sum += static_cast<double>(tr.sociability);
        dom_sum += static_cast<double>(tr.dominance_drive);
        care_sum += static_cast<double>(tr.parental_care);
        pack_sum += static_cast<double>(tr.pack_coordination);
        dim_sum += static_cast<double>(tr.sexual_dimorphism);
        plastic_delta_sum += static_cast<double>(compute_brain_plasticity_delta(pool_.brain[i], pool_.brain_state[i]));
        mate_sel_sum += static_cast<double>(tr.mate_selectivity);
        court_score_sum += static_cast<double>(std::max(pool_.courtship_display_score[i], pool_.courtship_song_score[i]));

        if (pool_.group_id[i] != 0U && pool_.group_size_cached[i] >= 2U) {
            ++stats.grouped_entities;
            seen_groups.push_back(pool_.group_id[i]);
        }
        if (pool_.social_role[i] == SocialRole::Alpha) {
            ++stats.alpha_entities;
        } else if (pool_.social_role[i] == SocialRole::Juvenile && pool_.is_alive(pool_.family_parent[i])) {
            ++stats.bonded_juveniles;
        }
        if (pool_.sex[i] == BiologicalSex::Male) {
            ++stats.sex_male;
        } else if (pool_.sex[i] == BiologicalSex::Female) {
            ++stats.sex_female;
        } else {
            ++stats.sex_hermaphrodite;
        }
        if (tr.aquatic_terrestrial < 0.35f) {
            ++stats.habitat_aquatic;
        } else if (tr.aquatic_terrestrial <= 0.65f) {
            ++stats.habitat_amphibious;
        } else {
            ++stats.habitat_terrestrial;
        }
        if (pool_.body[i].total_wing_area > 4.0f) {
            ++stats.habitat_aerial;
        }
        if (pool_.generation[i] > stats.max_generation) {
            stats.max_generation = pool_.generation[i];
        }
        stats.total_cells += pool_.body[i].grown_count;
        if ((pool_.flags[i] & kEntityFlagDormant) != 0U) {
            ++stats.dormant_entities;
        }
        if ((pool_.flags[i] & kEntityFlagSpore) != 0U) {
            ++stats.spore_entities;
        }
        if (pool_.latch_type[i] != LatchType::None) {
            ++stats.latched_entities;
        }
        const auto& tc = pool_.body[i].type_counts;
        for (uint32_t t = 0; t < kCellTypeCount; ++t) {
            stats.cell_type_counts[t] += tc[t];
        }

        // Classify trophic niche (every living entity maps to exactly one category).
        const uint8_t n_photo = tc[static_cast<size_t>(CellType::Photosynthesizer)];
        const uint8_t n_mouth = tc[static_cast<size_t>(CellType::Mouth)];
        const uint8_t n_spike = tc[static_cast<size_t>(CellType::Spike)];
        const uint8_t n_grip = tc[static_cast<size_t>(CellType::Grip)];
        if (pool_.latch_type[i] == LatchType::Host ||
            (n_grip > 0U && n_mouth == 0U && n_photo == 0U && n_spike == 0U)) {
            ++stats.trophic_parasites;
        } else if (n_photo > 0U && n_mouth == 0U && n_spike == 0U) {
            ++stats.trophic_autotrophs;
        } else if (n_mouth > 0U || n_spike > 0U) {
            if (tr.diet < 0.30f) {
                ++stats.trophic_herbivores;
            } else if (tr.diet < 0.65f) {
                ++stats.trophic_omnivores;
            } else if (n_spike > 0U) {
                ++stats.trophic_carnivores;
            } else {
                ++stats.trophic_scavengers;
            }
        } else if (n_photo > 0U) {
            ++stats.trophic_autotrophs;
        } else if (tr.diet >= 0.55f) {
            ++stats.trophic_scavengers;
        } else {
            ++stats.trophic_herbivores;
        }
    }

    const MicroFaunaSummary msum = micro_pool_.compute_summary();
    stats.micro_fauna_count = msum.total;
    stats.micro_insects = msum.insects;
    stats.micro_beetles = msum.beetles;
    stats.micro_plankton = msum.plankton;
    stats.micro_fauna_biomass = msum.biomass;

    const WorldObjectSummary osum = world_objects_.compute_summary();
    stats.world_objects_count = osum.total;
    stats.carcass_count = osum.carcasses;
    stats.egg_count = osum.eggs;
    stats.food_cache_count = osum.food_caches;
    stats.world_objects_biomass = osum.total_biomass;
    stats.total_eggs_laid = total_eggs_laid_;
    stats.total_eggs_hatched = total_eggs_hatched_;
    stats.total_eggs_eaten = total_eggs_eaten_;
    stats.total_carcasses_spawned = total_carcasses_spawned_;
    stats.effective_sea_level_z = fields_.effective_sea_level_z();

    stats.entity_biomass = entity_bio;
    stats.total_matter = matter.total() + entity_bio + msum.biomass + osum.total_biomass;
    if (!seen_groups.empty()) {
        std::sort(seen_groups.begin(), seen_groups.end());
        seen_groups.erase(std::unique(seen_groups.begin(), seen_groups.end()), seen_groups.end());
        stats.active_groups = static_cast<uint32_t>(seen_groups.size());
    }
    if (pool_.count() > 0U) {
        const double inv_n = 1.0 / static_cast<double>(pool_.count());
        stats.mean_energy = energy_sum * inv_n;
        stats.mean_genome_length = genome_len_sum * inv_n;
        stats.mean_mutation_rate = mut_rate_sum * inv_n;
        stats.mean_diet = diet_sum * inv_n;
        stats.mean_toxin_resistance = tox_res_sum * inv_n;
        stats.mean_temp_preference = temp_pref_sum * inv_n;
        stats.mean_mating_preference = mating_pref_sum * inv_n;
        stats.mean_cells_per_entity = static_cast<double>(stats.total_cells) * inv_n;
        stats.mean_oxygen = oxy_sum * inv_n;
        stats.mean_hydration = hyd_sum * inv_n;
        stats.mean_aquatic_terrestrial = aq_terr_sum * inv_n;
        stats.mean_sociability = soc_sum * inv_n;
        stats.mean_dominance_drive = dom_sum * inv_n;
        stats.mean_parental_care = care_sum * inv_n;
        stats.mean_pack_coordination = pack_sum * inv_n;
        stats.mean_sexual_dimorphism = dim_sum * inv_n;
        stats.mean_brain_plasticity_delta = plastic_delta_sum * inv_n;
        stats.mean_mate_selectivity = mate_sel_sum * inv_n;
        stats.mean_courtship_score = court_score_sum * inv_n;
    }
    stats.global_sunlight = fields_.cycle_state().global_sunlight;
    stats.global_temp_offset = fields_.cycle_state().global_temp_offset;
    stats.day_phase = fields_.cycle_state().day_phase;
    stats.season_phase = fields_.cycle_state().season_phase;
    stats.current_weather_kind = fields_.weather_state().global_kind;
    stats.mean_wind_speed = std::hypot(fields_.weather_state().base_wind_vx, fields_.weather_state().base_wind_vy);
    return stats;
}

uint32_t Simulation::find_dense_by_id(uint64_t entity_id) const noexcept {
    return pool_.find_dense_by_id(entity_id);
}

uint32_t Simulation::pick_entity_at(float wx, float wy, float max_dist) const noexcept {
    if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(max_dist) || max_dist <= 0.0f) {
        return EntityHandle::kInvalidSlot;
    }
    const float qx = apply_topology_coord(wx, config_.world_width, config_.topology);
    const float qy = apply_topology_coord(wy, config_.world_height, config_.topology);
    uint32_t best = EntityHandle::kInvalidSlot;
    float best_score = max_dist;
    const uint32_t n = pool_.count();
    if (spatial_hash_.indexed_count() == n && n > 64U) {
        spatial_hash_.query_circle(
            qx, qy, max_dist, pool_.x.data(), pool_.y.data(), pool_.radius.data(), true,
            [&](uint32_t i, float, float, float dist_sq) {
                if (i >= n) return;
                const float dist = std::sqrt(dist_sq);
                const float eff_dist = std::max(0.0f, dist - pool_.radius[i]);
                if (eff_dist < best_score || (eff_dist == best_score && i > best)) {
                    best_score = eff_dist;
                    best = i;
                }
            }
        );
        return best;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const Vec2 d = shortest_delta_vec(
            {qx, qy}, {pool_.x[i], pool_.y[i]},
            config_.world_width, config_.world_height, config_.topology
        );
        const float dist = std::sqrt(d.length_sq());
        const float eff_dist = std::max(0.0f, dist - pool_.radius[i]);
        if (eff_dist <= best_score) {
            best_score = eff_dist;
            best = i;
        }
    }
    return best;
}

uint32_t Simulation::pick_entity_at_3d(float wx, float wy, float wz, float max_dist) const noexcept {
    if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz) ||
        !std::isfinite(max_dist) || max_dist <= 0.0f) {
        return EntityHandle::kInvalidSlot;
    }
    const float qx = apply_topology_coord(wx, config_.world_width, config_.topology);
    const float qy = apply_topology_coord(wy, config_.world_height, config_.topology);
    uint32_t best = EntityHandle::kInvalidSlot;
    float best_score = max_dist;
    const uint32_t n = pool_.count();
    if (spatial_hash_.indexed_count() == n && n > 64U) {
        spatial_hash_.query_circle(
            qx, qy, max_dist, pool_.x.data(), pool_.y.data(), pool_.radius.data(), true,
            [&](uint32_t i, float, float, float dist_sq) {
                if (i >= n) return;
                const float dz = pool_.z[i] - wz;
                const float dist = std::sqrt(dist_sq + dz * dz);
                const float eff_dist = std::max(0.0f, dist - pool_.radius[i]);
                if (eff_dist < best_score || (eff_dist == best_score && i > best)) {
                    best_score = eff_dist;
                    best = i;
                }
            }
        );
        return best;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const Vec2 dxy = shortest_delta_vec(
            {qx, qy}, {pool_.x[i], pool_.y[i]},
            config_.world_width, config_.world_height, config_.topology
        );
        const float dz = pool_.z[i] - wz;
        const float dist = std::sqrt(dxy.length_sq() + dz * dz);
        const float eff_dist = std::max(0.0f, dist - pool_.radius[i]);
        if (eff_dist <= best_score) {
            best_score = eff_dist;
            best = i;
        }
    }
    return best;
}

uint32_t Simulation::pick_entity_ray(Vec3 ray_origin, Vec3 ray_dir, float max_dist) const noexcept {
    if (!std::isfinite(ray_origin.x) || !std::isfinite(ray_origin.y) || !std::isfinite(ray_origin.z) ||
        !std::isfinite(max_dist) || max_dist <= 0.0f) {
        return EntityHandle::kInvalidSlot;
    }
    const Vec3 dir = ray_dir.normalized({0.0f, 0.0f, 0.0f});
    if (dir.length_sq() < 0.5f) {
        return EntityHandle::kInvalidSlot;
    }

    uint32_t best = EntityHandle::kInvalidSlot;
    bool best_direct = false;
    float best_metric = max_dist;
    float best_t = std::numeric_limits<float>::infinity();

    const uint32_t n = pool_.count();
    const bool toroidal = (config_.topology == Topology::Toroidal);
    const int wrap_lo = toroidal ? -1 : 0;
    const int wrap_hi = toroidal ? 1 : 0;

    auto test_candidate = [&](uint32_t i, float shift_x, float shift_y) noexcept {
        const float hit_r = std::max(pool_.radius[i], 2.5f);
        const Vec3 center{
            pool_.x[i] + shift_x,
            pool_.y[i] + shift_y,
            pool_.z[i]
        };
        const Vec3 oc = center - ray_origin;
        const float t = oc.dot(dir);
        if (t < 0.0f) {
            return;
        }
        const Vec3 closest = ray_origin + dir * t;
        const float perp = (center - closest).length();
        const float eff_dist = std::max(0.0f, perp - hit_r);
        if (eff_dist > max_dist) {
            return;
        }
        const bool is_direct = (eff_dist <= 1e-4f);
        if (is_direct) {
            if (!best_direct || t < best_t || (t == best_t && i < best)) {
                best_direct = true;
                best_t = t;
                best_metric = 0.0f;
                best = i;
            }
        } else if (!best_direct) {
            if (eff_dist < best_metric - 1e-4f ||
                (std::abs(eff_dist - best_metric) <= 1e-4f && (t < best_t || (t == best_t && i < best)))) {
                best_metric = eff_dist;
                best_t = t;
                best = i;
            }
        }
    };

    if (n > 256U && spatial_hash_.indexed_count() == n) {
        for (int wy = wrap_lo; wy <= wrap_hi; ++wy) {
            const float shift_y = static_cast<float>(wy) * config_.world_height;
            for (int wx = wrap_lo; wx <= wrap_hi; ++wx) {
                const float shift_x = static_cast<float>(wx) * config_.world_width;
                spatial_hash_.query_ray_2d(
                    ray_origin.x - shift_x,
                    ray_origin.y - shift_y,
                    dir.x,
                    dir.y,
                    max_dist,
                    [&](uint32_t idx) { test_candidate(idx, shift_x, shift_y); }
                );
            }
        }
        return best;
    }

    for (uint32_t i = 0; i < n; ++i) {
        for (int wy = wrap_lo; wy <= wrap_hi; ++wy) {
            const float shift_y = static_cast<float>(wy) * config_.world_height;
            for (int wx = wrap_lo; wx <= wrap_hi; ++wx) {
                const float shift_x = static_cast<float>(wx) * config_.world_width;
                test_candidate(i, shift_x, shift_y);
            }
        }
    }
    return best;
}

uint32_t Simulation::find_species_member(uint32_t species_id) const noexcept {
    uint32_t best = EntityHandle::kInvalidSlot;
    float best_energy = -1.0f;
    const uint32_t n = pool_.count();
    for (uint32_t i = 0; i < n; ++i) {
        if (pool_.species_id[i] == species_id && pool_.energy[i] > best_energy) {
            best_energy = pool_.energy[i];
            best = i;
        }
    }
    return best;
}

void Simulation::apply_live_climate(const LiveClimateUpdate& upd) {
    if (upd.has_base_temperature && std::isfinite(upd.base_temperature)) {
        config_.base_temperature = std::clamp(upd.base_temperature, -20.0f, 60.0f);
    }
    if (upd.has_temp_season_amp && std::isfinite(upd.temp_season_amp)) {
        config_.temp_season_amp = std::clamp(upd.temp_season_amp, 0.0f, 35.0f);
    }
    if (upd.has_temp_day_amp && std::isfinite(upd.temp_day_amp)) {
        config_.temp_day_amp = std::clamp(upd.temp_day_amp, 0.0f, 20.0f);
    }
    if (upd.has_plant_growth_rate && std::isfinite(upd.plant_growth_rate)) {
        config_.plant_growth_rate = std::clamp(upd.plant_growth_rate, 0.0f, 1.0f);
    }
    if (upd.has_current_strength && std::isfinite(upd.current_strength)) {
        config_.current_strength = std::clamp(upd.current_strength, 0.0f, 80.0f);
    }
    if (upd.has_mutation_rate_scale && std::isfinite(upd.mutation_rate_scale)) {
        config_.mutation_rate_scale = std::clamp(upd.mutation_rate_scale, 0.0f, 10.0f);
    }
    if (upd.has_abiogenesis_floor) {
        config_.abiogenesis_floor = std::min(upd.abiogenesis_floor, config_.max_entities);
    }
    if (upd.has_enable_ecology) {
        config_.enable_ecology = upd.enable_ecology;
    }
    if (upd.has_enable_reproduction) {
        config_.enable_reproduction = upd.enable_reproduction;
    }
    if (upd.has_enable_social) {
        config_.enable_social = upd.enable_social;
    }
    if (upd.has_enable_weather) {
        config_.enable_weather = upd.enable_weather;
    }
    if (upd.has_weather_mode &&
        static_cast<uint8_t>(upd.weather_mode) <= static_cast<uint8_t>(WeatherMode::PinnedSnowStorm)) {
        config_.weather_mode = upd.weather_mode;
    }
    if (upd.has_weather_intensity && std::isfinite(upd.weather_intensity)) {
        config_.weather_intensity = std::clamp(upd.weather_intensity, 0.0f, 3.0f);
    }
    fields_.sync_live_config(config_, tick_);
}

uint32_t Simulation::apply_terrain_sculpt_brush(float wx, float wy, float radius, float delta_height) {
    const uint32_t modified = fields_.apply_terrain_sculpt_brush(wx, wy, radius, delta_height);
    if (modified == 0U) {
        return 0U;
    }

    const uint32_t gw = fields_.width();
    const uint32_t gh = fields_.height();
    const float cw = fields_.cell_width();
    const float ch = fields_.cell_height();
    const int max_ring = static_cast<int>(std::max(gw, gh));
    const auto& rocks = fields_.rock_mask();
    const bool raising = (delta_height > 0.0f);
    const float brush_infl_r = radius + std::max(cw, ch) * 1.5f;
    const float brush_infl_r_sq = brush_infl_r * brush_infl_r;
    bool any_moved = false;

    auto find_nearest_open_cell = [&](float px, float py, float& out_x, float& out_y) -> bool {
        int gx = 0;
        int gy = 0;
        fields_.world_to_grid(px, py, gx, gy);
        for (int r = 1; r <= max_ring; ++r) {
            for (int dy = -r; dy <= r; ++dy) {
                const int step_x = (std::abs(dy) == r) ? 1 : (2 * r);
                for (int dx = -r; dx <= r; dx += step_x) {
                    const int tx = gx + dx;
                    const int ty = gy + dy;
                    if (config_.topology == Topology::Bounded &&
                        (tx < 0 || tx >= static_cast<int>(gw) || ty < 0 || ty >= static_cast<int>(gh))) {
                        continue;
                    }
                    const uint32_t idx = fields_.index_of(tx, ty);
                    if (rocks[idx] == 0U) {
                        const uint32_t fx = idx % gw;
                        const uint32_t fy = idx / gw;
                        out_x = (static_cast<float>(fx) + 0.5f) * cw;
                        out_y = (static_cast<float>(fy) + 0.5f) * ch;
                        return true;
                    }
                }
            }
        }
        return false;
    };

    const uint32_t n = pool_.count();
    for (uint32_t i = 0; i < n; ++i) {
        bool pose_dirty = false;
        if (raising) {
            const float core_rz = std::max(0.5f, pool_.blueprint[i].segments[0].radius_y);
            const float terr_here = fields_.sample_height(pool_.x[i], pool_.y[i]);
            const bool overflying_rock = (pool_.z[i] - core_rz) > (terr_here + kRockBarrierHeight);
            bool overlapping = !overflying_rock && fields_.is_rock_at(pool_.x[i], pool_.y[i]);
            if (!overflying_rock && !overlapping && pool_.body[i].grown_count > 1U) {
                const float ca = std::cos(pool_.yaw[i]);
                const float sa = std::sin(pool_.yaw[i]);
                const auto& bp = pool_.blueprint[i];
                const auto& b = pool_.body[i];
                for (uint32_t k = 0; k < bp.count; ++k) {
                    if (!b.is_segment_grown(k)) continue;
                    const Vec3 lm = b.poses[k].local_mid();
                    const Vec2 off = local_to_world_offset(lm.x, lm.y, ca, sa);
                    if (fields_.is_rock_at(pool_.x[i] + off.x, pool_.y[i] + off.y)) {
                        overlapping = true;
                        break;
                    }
                }
            }
            if (overlapping) {
                float nx = 0.0f;
                float ny = 0.0f;
                if (find_nearest_open_cell(pool_.x[i], pool_.y[i], nx, ny)) {
                    pool_.x[i] = nx;
                    pool_.y[i] = ny;
                    pool_.vx[i] = 0.0f;
                    pool_.vy[i] = 0.0f;
                    pool_.vz[i] = 0.0f;
                    pool_.omega_yaw[i] = 0.0f;
                    if (pool_.latch_type[i] == LatchType::CarryObject) {
                        release_carried_object(i);
                    }
                    pool_.latch_type[i] = LatchType::None;
                    pool_.latch_target[i] = kInvalidHandle;
                    any_moved = true;
                    pose_dirty = true;
                }
            } else if (pool_.latch_type[i] == LatchType::CarryObject) {
                // If rock was sculpted onto the carried object itself (and it is not safely
                // overflying the rock barrier), release it so the WorldObject pass relocates it.
                const uint32_t od = world_objects_.resolve_dense(pool_.carried_object_handle[i]);
                if (od != WorldObjectHandle::kInvalidSlot &&
                    fields_.is_rock_at(world_objects_.x[od], world_objects_.y[od])) {
                    const float orad = std::max(0.5f, world_objects_.radius[od]);
                    const float obj_terr = fields_.sample_height(world_objects_.x[od], world_objects_.y[od]);
                    const bool obj_overflying = (world_objects_.z[od] - orad) > (obj_terr + kRockBarrierHeight);
                    if (!obj_overflying) {
                        release_carried_object(i);
                    }
                }
            }
        } else {
            if (pool_.latch_type[i] == LatchType::Rock) {
                const float ax = pool_.latch_anchor_x[i];
                const float ay = pool_.latch_anchor_y[i];
                const Vec2 d_brush = shortest_delta_vec(
                    {wx, wy}, {ax, ay}, config_.world_width, config_.world_height, config_.topology
                );
                if (d_brush.length_sq() <= brush_infl_r_sq) {
                    int gx = 0;
                    int gy = 0;
                    fields_.world_to_grid(ax, ay, gx, gy);
                    bool anchor_supported = false;
                    for (int dy = -1; dy <= 1 && !anchor_supported; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (fields_.is_rock_cell(gx + dx, gy + dy)) {
                                anchor_supported = true;
                                break;
                            }
                        }
                    }
                    if (!anchor_supported) {
                        const float h_anc = fields_.sample_height(ax, ay);
                        const bool near_substrate = (pool_.latch_anchor_z[i] <= h_anc + pool_.radius[i] + 2.0f);
                        const bool cliff_ok = fields_.sample_slope(ax, ay) >= 0.38f;
                        const bool seafloor_ok = fields_.sample_effective_water_depth(ax, ay) > 0.5f;
                        if (near_substrate && (cliff_ok || seafloor_ok)) {
                            anchor_supported = true;
                        }
                    }
                    if (!anchor_supported) {
                        pool_.latch_type[i] = LatchType::None;
                        pool_.latch_target[i] = kInvalidHandle;
                    }
                }
            }
        }
        // Keep entity Z safely above sculpted terrain.
        const float min_z = fields_.sample_height(pool_.x[i], pool_.y[i]) +
                            std::max(0.5f, pool_.blueprint[i].segments[0].radius_y);
        if (pool_.z[i] < min_z) {
            pool_.z[i] = min_z;
            pose_dirty = true;
        }
        if (pose_dirty) {
            sync_entity_poses(i);
        }
    }

    // Relocate uncarried WorldObjects (including any just released above) out of newly sculpted
    // rock cells and lift all WorldObjects safely above raised terrain.
    bool any_obj_moved = false;
    const uint32_t obj_count = world_objects_.count();
    for (uint32_t o = 0; o < obj_count; ++o) {
        const bool is_carried = (world_objects_.flags[o] & kWorldObjectFlagCarried) != 0U;
        const float orad = std::max(0.5f, world_objects_.radius[o]);
        if (!is_carried && raising && fields_.is_rock_at(world_objects_.x[o], world_objects_.y[o])) {
            float nx = 0.0f;
            float ny = 0.0f;
            if (find_nearest_open_cell(world_objects_.x[o], world_objects_.y[o], nx, ny)) {
                world_objects_.x[o] = nx;
                world_objects_.y[o] = ny;
                world_objects_.vx[o] = 0.0f;
                world_objects_.vy[o] = 0.0f;
                world_objects_.vz[o] = 0.0f;
                any_obj_moved = true;
            }
        }
        const float min_obj_z = fields_.sample_height(world_objects_.x[o], world_objects_.y[o]) + orad * 0.55f;
        if (world_objects_.z[o] < min_obj_z) {
            world_objects_.z[o] = min_obj_z;
            if (is_carried) {
                const uint32_t cd = pool_.resolve_dense(world_objects_.carrier_handle[o]);
                if (cd != EntityHandle::kInvalidSlot && pool_.latch_type[cd] == LatchType::CarryObject) {
                    pool_.latch_anchor_z[cd] = min_obj_z;
                }
            }
        }
    }

    if (any_moved) {
        spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
    }
    if (any_obj_moved) {
        world_objects_.rebuild_spatial_grid(config_);
    }
    return modified;
}

uint32_t Simulation::apply_rock_brush(float wx, float wy, float radius, bool add_rock) {
    const float delta_h = add_rock
        ? (2.0f * config_.terrain_height_scale)
        : (-2.0f * config_.terrain_height_scale);
    return apply_terrain_sculpt_brush(wx, wy, radius, delta_h);
}

uint32_t Simulation::cull_in_radius(float wx, float wy, float radius) {
    if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(radius) || radius <= 0.0f) {
        return 0U;
    }
    const float qx = apply_topology_coord(wx, config_.world_width, config_.topology);
    const float qy = apply_topology_coord(wy, config_.world_height, config_.topology);
    const float r_sq = radius * radius;

    uint32_t culled = 0U;
    for (uint32_t i = pool_.count(); i-- > 0U;) {
        const Vec2 d = shortest_delta_vec(
            {qx, qy}, {pool_.x[i], pool_.y[i]},
            config_.world_width, config_.world_height, config_.topology
        );
        if (d.length_sq() <= r_sq) {
            if (pool_.latch_type[i] == LatchType::CarryObject) {
                release_carried_object(i);
            }
            const float bio = pool_.biomass[i];
            const float px = pool_.x[i];
            const float py = pool_.y[i];
            const uint32_t sp = pool_.species_id[i];
            if (pool_.despawn_dense(i)) {
                (void)fields_.deposit_detritus(px, py, bio);
                phylogeny_.on_entity_died(sp, tick_);
                ++total_deaths_;
                ++culled;
            }
        }
    }
    if (culled > 0U) {
        spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
    }
    return culled;
}

uint32_t Simulation::cull_fraction(float fraction, uint64_t seed_salt) {
    if (!std::isfinite(fraction) || fraction <= 0.0f || pool_.empty()) {
        return 0U;
    }
    const float frac = std::clamp(fraction, 0.0f, 1.0f);
    Rng rng(derive_seed(config_.seed, tick_ ^ 0xC011ULL, seed_salt + 1ULL));

    // Collect indices in ascending entity-ID order for determinism, then select.
    std::vector<uint32_t> order(pool_.count());
    for (uint32_t i = 0; i < pool_.count(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return pool_.id[a] < pool_.id[b];
    });
    const uint32_t target_cull = static_cast<uint32_t>(std::round(static_cast<double>(order.size()) * frac));
    if (target_cull == 0U) {
        return 0U;
    }

    // Fisher-Yates partial shuffle for deterministic uniform cull.
    std::vector<uint64_t> to_kill;
    to_kill.reserve(target_cull);
    for (uint32_t k = 0; k < target_cull && k < order.size(); ++k) {
        const uint32_t j = k + rng.range_u32(static_cast<uint32_t>(order.size() - k));
        std::swap(order[k], order[j]);
        to_kill.push_back(pool_.id[order[k]]);
    }

    uint32_t culled = 0U;
    for (uint64_t eid : to_kill) {
        const uint32_t idx = find_dense_by_id(eid);
        if (idx != EntityHandle::kInvalidSlot) {
            if (pool_.latch_type[idx] == LatchType::CarryObject) {
                release_carried_object(idx);
            }
            const float bio = pool_.biomass[idx];
            const float px = pool_.x[idx];
            const float py = pool_.y[idx];
            const uint32_t sp = pool_.species_id[idx];
            if (pool_.despawn_dense(idx)) {
                (void)fields_.deposit_detritus(px, py, bio);
                phylogeny_.on_entity_died(sp, tick_);
                ++total_deaths_;
                ++culled;
            }
        }
    }
    if (culled > 0U) {
        spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
    }
    return culled;
}

bool Simulation::kill_entity_by_id(uint64_t entity_id) {
    const uint32_t idx = find_dense_by_id(entity_id);
    if (idx == EntityHandle::kInvalidSlot) {
        return false;
    }
    if (pool_.latch_type[idx] == LatchType::CarryObject) {
        release_carried_object(idx);
    }
    const float bio = pool_.biomass[idx];
    const float px = pool_.x[idx];
    const float py = pool_.y[idx];
    const uint32_t sp = pool_.species_id[idx];
    if (!pool_.despawn_dense(idx)) {
        return false;
    }
    (void)fields_.deposit_detritus(px, py, bio);
    phylogeny_.on_entity_died(sp, tick_);
    ++total_deaths_;
    spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
    return true;
}

void Simulation::apply_mutated_genome(uint32_t i, const Genome& g) noexcept {
    pool_.blueprint[i] = g.blueprint;
    pool_.traits[i] = g.traits;
    pool_.brain[i] = g.brain;
    init_brain_runtime(
        pool_.brain_state[i],
        pool_.brain[i],
        pool_.energy[i] / std::max(pool_.max_energy[i], 1e-4f),
        pool_.hp[i] / std::max(pool_.max_hp[i], 1e-4f),
        std::min(2.0f, pool_.toxin_load[i] * 0.05f)
    );
    pool_.color_r[i] = g.traits.base_r;
    pool_.color_g[i] = g.traits.base_g;
    pool_.color_b[i] = g.traits.base_b;
    // Re-sync grown body to new blueprint count without losing grown progress.
    const uint32_t keep_grown = std::clamp<uint32_t>(pool_.body[i].grown_count, 1U, g.blueprint.count);
    init_body_state(pool_.body[i], g.blueprint, keep_grown, config_.linear_drag);
    if (pool_.latch_type[i] == LatchType::CarryObject) {
        release_carried_object(i);
    }
    pool_.latch_type[i] = LatchType::None;
    pool_.latch_target[i] = kInvalidHandle;
    // Detach any incoming Host latches targeting this entity whose segment layout just changed.
    const uint32_t n = pool_.count();
    for (uint32_t j = 0; j < n; ++j) {
        if (pool_.latch_type[j] == LatchType::Host &&
            pool_.resolve_dense(pool_.latch_target[j]) == i) {
            pool_.latch_type[j] = LatchType::None;
            pool_.latch_target[j] = kInvalidHandle;
        }
    }
    pool_.sync_body_scalars(i);
    pool_.sync_trait_scalars(i);
    pool_.energy[i] = std::min(pool_.energy[i], pool_.max_energy[i]);
    const float terr_z = fields_.sample_height(pool_.x[i], pool_.y[i]);
    const float clearance = compute_standing_clearance(pool_.blueprint[i], pool_.body[i]);
    if (pool_.z[i] < terr_z + clearance) {
        pool_.z[i] = terr_z + clearance;
    }
    sync_entity_poses(i);
}

bool Simulation::mutate_entity_by_id(uint64_t entity_id, float intensity, uint64_t seed_salt) {
    const uint32_t i = find_dense_by_id(entity_id);
    if (i == EntityHandle::kInvalidSlot) {
        return false;
    }
    const float scale = std::clamp(std::isfinite(intensity) ? intensity : 1.0f, 0.1f, 8.0f);
    Rng rng(derive_seed(config_.seed, pool_.id[i] ^ (tick_ * 0x9E37ULL), seed_salt + 17ULL));
    Genome g = extract_genome(i);
    const uint32_t muts = mutate_genome(g, rng, std::max(1.0f, scale * 2.5f));
    sanitize_genome(g);
    apply_mutated_genome(i, g);
    total_mutations_ += std::max(1U, muts);
    spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
    return true;
}

uint32_t Simulation::mutate_in_radius(
    float wx, float wy, float radius, float intensity, uint64_t seed_salt
) {
    if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(radius) || radius <= 0.0f) {
        return 0U;
    }
    const float qx = apply_topology_coord(wx, config_.world_width, config_.topology);
    const float qy = apply_topology_coord(wy, config_.world_height, config_.topology);
    const float r_sq = radius * radius;
    const float scale = std::clamp(std::isfinite(intensity) ? intensity : 1.0f, 0.1f, 8.0f);

    uint32_t count = 0U;
    for (uint32_t i = 0; i < pool_.count(); ++i) {
        const Vec2 d = shortest_delta_vec(
            {qx, qy}, {pool_.x[i], pool_.y[i]},
            config_.world_width, config_.world_height, config_.topology
        );
        if (d.length_sq() <= r_sq) {
            Rng rng(derive_seed(config_.seed, pool_.id[i] ^ (tick_ * 0x517CULL), seed_salt + count + 3ULL));
            Genome g = extract_genome(i);
            const uint32_t muts = mutate_genome(g, rng, std::max(1.0f, scale * 2.0f));
            sanitize_genome(g);
            apply_mutated_genome(i, g);
            total_mutations_ += std::max(1U, muts);
            ++count;
        }
    }
    if (count > 0U) {
        spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
    }
    return count;
}

EntityHandle Simulation::spawn_archetype_at(uint32_t archetype_idx, float wx, float wy, uint64_t seed_salt) {
    if (!std::isfinite(wx) || !std::isfinite(wy) || pool_.full()) {
        return kInvalidHandle;
    }
    const float px = apply_topology_coord(wx, config_.world_width, config_.topology);
    const float py = apply_topology_coord(wy, config_.world_height, config_.topology);
    if (fields_.is_rock_at(px, py)) {
        return kInvalidHandle;
    }

    const uint32_t arch = archetype_idx % kArchetypeCount;
    Rng rng(derive_seed(config_.seed, tick_ ^ 0x5A01ULL, seed_salt + pool_.next_id()));
    Genome g = make_archetype_genome(arch);
    g.traits.temp_preference = fields_.sample_temperature(px, py);
    g.traits = sanitize_traits(g.traits);

    EntitySpawnDesc desc{};
    desc.x = px;
    desc.y = py;
    const float terr_z = fields_.sample_height(px, py);
    const float sea_z = fields_.effective_sea_level_z();
    const bool is_winged = blueprint_has_wings(g.blueprint);
    desc.yaw = rng.uniform_f32(-kPi, kPi);
    if (is_winged) {
        desc.z = std::max(terr_z, sea_z) + 22.0f;
        desc.vx = std::cos(desc.yaw) * 18.0f;
        desc.vy = std::sin(desc.yaw) * 18.0f;
    } else if (sea_z - terr_z > 6.0f && g.traits.aquatic_terrestrial < 0.35f &&
               arch != static_cast<uint32_t>(ArchetypeKind::KelpAutotroph)) {
        desc.z = terr_z + 0.5f * (sea_z - terr_z);
    } else {
        desc.z = terr_z;
    }
    desc.species_id = arch + 1U;
    desc.flags = kEntityFlagAlive;
    desc.use_blueprint = true;
    desc.blueprint = g.blueprint;
    desc.use_brain = true;
    desc.brain = g.brain;
    desc.generation = 0U;
    desc.initial_grown_segments = 0U; // Fully grown for immediate sandbox fun
    desc.drag_scale = config_.linear_drag;
    desc.traits = g.traits;
    desc.use_traits_color = true;
    desc.initial_energy_ratio = 0.70f;
    desc.sex = (g.traits.sexual_dimorphism < 0.25f)
        ? BiologicalSex::Hermaphrodite
        : (rng.chance(0.5f) ? BiologicalSex::Male : BiologicalSex::Female);

    const EntityHandle h = spawn_entity(desc);
    if (h.is_valid()) {
        spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
    }
    return h;
}

EntityHandle Simulation::spawn_genome_at(
    const Genome& genome,
    float wx,
    float wy,
    uint32_t preferred_species_id,
    uint32_t generation
) {
    if (!std::isfinite(wx) || !std::isfinite(wy) || pool_.full()) {
        return kInvalidHandle;
    }
    const float px = apply_topology_coord(wx, config_.world_width, config_.topology);
    const float py = apply_topology_coord(wy, config_.world_height, config_.topology);
    if (fields_.is_rock_at(px, py)) {
        return kInvalidHandle;
    }

    Genome g = genome;
    sanitize_genome(g);

    EntitySpawnDesc desc{};
    desc.x = px;
    desc.y = py;
    const float terr_z = fields_.sample_height(px, py);
    const float sea_z = fields_.effective_sea_level_z();
    if (blueprint_has_wings(g.blueprint)) {
        desc.z = std::max(terr_z, sea_z) + 22.0f;
        desc.vx = 18.0f;
    } else {
        desc.z = terr_z;
    }
    desc.yaw = 0.0f;
    desc.species_id = preferred_species_id;
    desc.flags = kEntityFlagAlive;
    desc.use_blueprint = true;
    desc.blueprint = g.blueprint;
    desc.use_brain = true;
    desc.brain = g.brain;
    desc.generation = generation;
    desc.initial_grown_segments = 0U;
    desc.drag_scale = config_.linear_drag;
    desc.traits = g.traits;
    desc.use_traits_color = true;
    desc.initial_energy_ratio = 0.72f;
    desc.sex = (g.traits.sexual_dimorphism < 0.25f)
        ? BiologicalSex::Hermaphrodite
        : (((pool_.next_id() & 1ULL) == 0ULL) ? BiologicalSex::Male : BiologicalSex::Female);

    const EntityHandle h = spawn_entity(desc);
    if (h.is_valid()) {
        spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
    }
    return h;
}

uint64_t Simulation::compute_state_hash() const noexcept {
    StateHasher hasher;
    hasher.mix_u64(tick_);
    hasher.mix_u64(total_spawns_);
    hasher.mix_u64(total_deaths_);
    hasher.mix_u64(total_spores_launched_);
    hasher.mix_u64(total_asexual_births_);
    hasher.mix_u64(total_sexual_births_);
    hasher.mix_u64(total_abiogenesis_spawns_);
    hasher.mix_u64(total_mutations_);
    hasher.mix_u64(total_cells_grown_);
    hasher.mix_u64(total_cells_severed_);
    hasher.mix_u32(next_group_id_);
    hasher.mix_u64(total_dominance_contests_);
    hasher.mix_u64(total_pack_kills_);
    hasher.mix_u64(total_parental_feeds_);
    hasher.mix_u64(total_eggs_laid_);
    hasher.mix_u64(total_eggs_hatched_);
    hasher.mix_u64(total_eggs_eaten_);
    hasher.mix_u64(total_carcasses_spawned_);
    hasher.mix_u64(total_courtship_matings_);
    hasher.mix_u64(total_symbiotic_cleanings_);
    hasher.mix_u64(total_cultural_imitations_);
    hasher.mix_u32(pool_.count());

    for (uint32_t i = 0; i < pool_.count(); ++i) {
        hasher.mix_u64(pool_.id[i]);
        hasher.mix_u64(pool_.parent_id[i]);
        hasher.mix_u32(pool_.species_id[i]);
        hasher.mix_u32(pool_.generation[i]);
        hasher.mix_u32(pool_.age_ticks[i]);
        hasher.mix_u32(pool_.spore_cooldown[i]);
        hasher.mix_u32(pool_.repro_cooldown[i]);
        hasher.mix_u8(pool_.flags[i]);
        hasher.mix_u8(pool_.touched_rock[i]);
        hasher.mix_u8(pool_.touched_entity[i]);
        hasher.mix_u8(static_cast<uint8_t>(pool_.latch_type[i]));
        hasher.mix_u32(pool_.carried_object_handle[i].slot);
        hasher.mix_u32(pool_.carried_object_handle[i].generation);
        hasher.mix_u8(pool_.latch_local_cell[i]);
        hasher.mix_u8(pool_.latch_host_cell[i]);
        hasher.mix_f32(pool_.latch_anchor_x[i]);
        hasher.mix_f32(pool_.latch_anchor_y[i]);
        hasher.mix_f32(pool_.latch_anchor_z[i]);
        hasher.mix_f32(pool_.x[i]);
        hasher.mix_f32(pool_.y[i]);
        hasher.mix_f32(pool_.z[i]);
        hasher.mix_f32(pool_.yaw[i]);
        hasher.mix_f32(pool_.pitch[i]);
        hasher.mix_f32(pool_.roll[i]);
        hasher.mix_f32(pool_.vx[i]);
        hasher.mix_f32(pool_.vy[i]);
        hasher.mix_f32(pool_.vz[i]);
        hasher.mix_f32(pool_.omega_yaw[i]);
        hasher.mix_f32(pool_.omega_pitch[i]);
        hasher.mix_f32(pool_.omega_roll[i]);
        hasher.mix_f32(pool_.gait_phase[i]);
        hasher.mix_f32(pool_.mass[i]);
        hasher.mix_f32(pool_.inertia[i]);
        hasher.mix_f32(pool_.radius[i]);
        hasher.mix_f32(pool_.energy[i]);
        hasher.mix_f32(pool_.hp[i]);
        hasher.mix_f32(pool_.biomass[i]);
        hasher.mix_f32(pool_.toxin_load[i]);
        hasher.mix_f32(pool_.oxygen[i]);
        hasher.mix_f32(pool_.hydration[i]);
        hasher.mix_f32(pool_.limb_contact_frac[i]);
        hasher.mix_f32(pool_.color_r[i]);
        hasher.mix_f32(pool_.color_g[i]);
        hasher.mix_f32(pool_.color_b[i]);

        hasher.mix_u8(static_cast<uint8_t>(pool_.sex[i]));
        hasher.mix_u32(pool_.group_id[i]);
        hasher.mix_u32(pool_.family_id[i]);
        hasher.mix_u8(static_cast<uint8_t>(pool_.social_role[i]));
        hasher.mix_f32(pool_.dominance_score[i]);
        hasher.mix_f32(pool_.dominance_elo[i]);
        hasher.mix_u32(pool_.dominance_wins[i]);
        hasher.mix_u32(pool_.dominance_cooldown[i]);
        hasher.mix_u32(pool_.group_alpha[i].slot);
        hasher.mix_u32(pool_.group_alpha[i].generation);
        hasher.mix_u32(pool_.family_parent[i].slot);
        hasher.mix_u32(pool_.family_parent[i].generation);
        hasher.mix_u32(pool_.pack_target[i].slot);
        hasher.mix_u32(pool_.pack_target[i].generation);
        hasher.mix_u32(pool_.pack_target_timer[i]);
        hasher.mix_f32(pool_.alarm_level[i]);
        hasher.mix_u32(pool_.isolation_ticks[i]);
        hasher.mix_u32(pool_.group_size_cached[i]);
        hasher.mix_u8(pool_.social_activity_flags[i]);
        hasher.mix_u32(pool_.spar_partner[i].slot);
        hasher.mix_u32(pool_.spar_partner[i].generation);
        hasher.mix_f32(pool_.courtship_display_score[i]);
        hasher.mix_f32(pool_.courtship_song_score[i]);
        hasher.mix_u32(pool_.stun_ticks[i]);
        hasher.mix_u32(pool_.web_ticks[i]);
        hasher.mix_f32(pool_.web_anchor_x[i]);
        hasher.mix_f32(pool_.web_anchor_y[i]);
        hasher.mix_f32(pool_.web_anchor_z[i]);
        hasher.mix_u32(pool_.vocal_cooldown[i]);
        hasher.mix_u32(pool_.launch_cooldown[i]);
        hasher.mix_u32(pool_.shock_cooldown[i]);

        const BodyState& b = pool_.body[i];
        hasher.mix_u32(b.grown_mask);
        hasher.mix_u8(b.grown_count);
        for (uint32_t k = 0; k < pool_.blueprint[i].count; ++k) {
            if (b.is_segment_grown(k)) {
                hasher.mix_f32(b.segment_hp[k]);
            }
        }

        const Genome g = extract_genome(i);
        hash_genome(g, hasher);
        hash_brain_runtime(pool_.brain_state[i], pool_.brain[i].synapse_count, hasher);
    }

    phylogeny_.hash_state(hasher);
    fields_.hash_state(hasher);
    micro_pool_.hash_state(hasher);
    acoustics_.hash_state(hasher);
    world_effects_.hash_state(hasher);
    world_objects_.hash_state(hasher);
    return hasher.finish();
}

} // namespace cc
