#include "cc/simulation.hpp"
#include "cc/rng.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cc {

namespace {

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
    fields_.init(config_);
    spawn_initial_population();

    // Build initial spatial index so callers inspecting before first step see valid data.
    spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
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
}

void Simulation::init_scratch_buffers() {
    contacts_.assign(static_cast<size_t>(config_.max_entities) * kMaxContactsPerEntity, CellContact{});
    contact_counts_.assign(config_.max_entities, 0U);
    body_dirty_.assign(config_.max_entities, 0U);
    mated_this_tick_.assign(config_.max_entities, 0U);
    sep_dx_.assign(config_.max_entities, 0.0f);
    sep_dy_.assign(config_.max_entities, 0.0f);
    pending_births_.reserve(config_.max_entities);
}

void Simulation::spawn_initial_population() {
    if (config_.initial_entities == 0U) {
        return;
    }

    Rng rng(derive_seed(config_.seed, 0ULL, 0x1A17ULL));
    const float margin = (config_.topology == Topology::Bounded)
        ? std::min(config_.hex_cell_radius * 3.0f, 0.25f * std::min(config_.world_width, config_.world_height))
        : 0.0f;

    std::vector<uint32_t> passable_indices;
    passable_indices.reserve(fields_.passable_cell_count());
    const auto& rocks = fields_.rock_mask();
    for (uint32_t idx = 0; idx < fields_.cell_count(); ++idx) {
        if (rocks[idx] == 0U) {
            passable_indices.push_back(idx);
        }
    }

    std::array<Genome, kArchetypeCount> archetypes{};
    for (uint32_t a = 0; a < kArchetypeCount; ++a) {
        archetypes[a] = make_archetype_genome(a);
    }
    const Genome aquatic_seed = make_aquatic_origin_seed_genome();

    for (uint32_t i = 0; i < config_.initial_entities; ++i) {
        float px = 0.0f;
        float py = 0.0f;
        bool found = false;

        const float clear_r = config_.hex_cell_radius * 2.5f;
        for (int attempt = 0; attempt < 64; ++attempt) {
            const float cx = rng.uniform_f32(margin, config_.world_width - margin);
            const float cy = rng.uniform_f32(margin, config_.world_height - margin);
            if (fields_.is_rock_at(cx, cy)) {
                continue;
            }
            if (attempt < 32 &&
                (fields_.is_rock_at(cx + clear_r, cy) || fields_.is_rock_at(cx - clear_r, cy) ||
                 fields_.is_rock_at(cx, cy + clear_r) || fields_.is_rock_at(cx, cy - clear_r))) {
                continue;
            }
            px = cx;
            py = cy;
            found = true;
            break;
        }

        if (!found && !passable_indices.empty()) {
            const uint32_t chosen = passable_indices[rng.range_u32(static_cast<uint32_t>(passable_indices.size()))];
            const uint32_t gx = chosen % fields_.width();
            const uint32_t gy = chosen / fields_.width();
            px = (static_cast<float>(gx) + rng.uniform_f32(0.15f, 0.85f)) * fields_.cell_width();
            py = (static_cast<float>(gy) + rng.uniform_f32(0.15f, 0.85f)) * fields_.cell_height();
        }

        const bool is_aquatic_origin = (config_.start_origin == StartOrigin::AquaticOrigin);
        uint32_t arch_idx = 0;
        if (!is_aquatic_origin) {
            const uint32_t roll = rng.range_u32(20U);
            if (roll < 3U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::AquaticGrazer);
            } else if (roll < 5U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::AquaticHunter);
            } else if (roll < 8U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::KelpAutotroph);
            } else if (roll < 11U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::AmphibiousCrawler);
            } else if (roll < 13U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::CoastalParasite);
            } else if (roll < 16U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::QuadrupedGrazer);
            } else if (roll < 18U) {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::RaptorialPredator);
            } else {
                arch_idx = static_cast<uint32_t>(ArchetypeKind::ArmoredScavenger);
            }
        }

        const Genome& chosen_g = is_aquatic_origin ? aquatic_seed : archetypes[arch_idx];
        const float ang = rng.uniform_f32(-kPi, kPi);
        const float init_speed = rng.uniform_f32(3.0f, 16.0f);

        EntitySpawnDesc desc{};
        desc.x = px;
        desc.y = py;
        desc.z = fields_.sample_height(px, py);
        desc.yaw = ang;
        desc.vx = std::cos(ang) * init_speed;
        desc.vy = std::sin(ang) * init_speed;
        desc.omega_yaw = rng.uniform_f32(-0.4f, 0.4f);
        desc.species_id = is_aquatic_origin ? 1U : (arch_idx + 1U);
        desc.use_blueprint = true;
        desc.blueprint = chosen_g.blueprint;
        desc.use_program = true;
        desc.program = chosen_g.program;
        desc.generation = 0U;
        desc.initial_grown_segments = std::clamp<uint32_t>(
            (desc.blueprint.count + 1U) / 2U + rng.range_u32(3U),
            2U,
            desc.blueprint.count
        );
        desc.drag_scale = config_.linear_drag;
        desc.use_traits_color = true;
        desc.initial_energy_ratio = rng.uniform_f32(0.28f, 0.72f);
        desc.biomass = 0.0f;

        PhysiologyTraits tr = chosen_g.traits;
        tr.temp_preference = config_.base_temperature + rng.uniform_f32(-6.0f, 6.0f);
        tr.mating_preference = rng.uniform_f32(0.35f, 0.75f);
        tr.mutation_rate = rng.uniform_f32(0.05f, 0.12f);
        tr.base_r = std::clamp(tr.base_r + rng.uniform_f32(-0.08f, 0.08f), 0.0f, 1.0f);
        tr.base_g = std::clamp(tr.base_g + rng.uniform_f32(-0.08f, 0.08f), 0.0f, 1.0f);
        tr.base_b = std::clamp(tr.base_b + rng.uniform_f32(-0.08f, 0.08f), 0.0f, 1.0f);
        desc.traits = sanitize_traits(tr);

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
        g.program = pool_.brain[dense_idx];
    }
    return g;
}

std::array<float, kGpSensorCount> Simulation::build_sensor_inputs(
    uint32_t i,
    float cos_a,
    float sin_a,
    float look_ahead
) const noexcept {
    std::array<float, kGpSensorCount> s{};
    const float px = pool_.x[i];
    const float py = pool_.y[i];
    const PhysiologyTraits& tr = pool_.traits[i];
    const VisionReading& vis = pool_.vision[i];
    const auto& pgrad = pool_.sensed_pheromone_grad[i];

    // Forward unit vector: (cos_a, sin_a); Left unit vector: (-sin_a, cos_a).
    const float lx_u = -sin_a;
    const float ly_u = cos_a;

    s[S_ENERGY] = pool_.energy[i] / std::max(pool_.max_energy[i], 1e-4f);
    s[S_HP] = pool_.hp[i] / std::max(pool_.max_hp[i], 1e-4f);
    s[S_OXYGEN] = pool_.oxygen[i];
    s[S_HYDRATION] = pool_.hydration[i];
    s[S_TOXIN] = std::min(5.0f, pool_.toxin_load[i] * 0.05f);
    s[S_SUN] = pool_.sensed_sunlight[i];
    s[S_TEMP_DIFF] = (pool_.sensed_temperature[i] - tr.temp_preference) * 0.05f;
    s[S_NUTRIENT] = pool_.sensed_nutrient[i];
    s[S_PLANT] = pool_.sensed_plant[i];
    s[S_DETRITUS] = pool_.sensed_detritus[i];

    const float depth_scale = std::max(config_.terrain_height_scale, 1.0f);
    const float wdepth = fields_.sample_water_depth(px, py) / depth_scale;
    const float probe_x = px + cos_a * look_ahead;
    const float probe_y = py + sin_a * look_ahead;
    const bool wall_ahead = (config_.topology == Topology::Bounded) &&
        (probe_x < 0.0f || probe_x >= config_.world_width ||
         probe_y < 0.0f || probe_y >= config_.world_height);
    const bool rock_ahead = wall_ahead || fields_.is_rock_at(probe_x, probe_y);
    const float h_here = fields_.sample_height(px, py);
    const float h_ahead = wall_ahead ? (h_here + look_ahead) : fields_.sample_height(probe_x, probe_y);
    const float slope_fwd = (pool_.touched_rock[i] != 0U || rock_ahead)
        ? 1.0f
        : std::clamp((h_ahead - h_here) / std::max(look_ahead, 1.0f), -2.0f, 2.0f);
    s[S_WATER_DEPTH] = std::clamp(wdepth, -2.0f, 2.0f);
    s[S_SLOPE_FWD] = slope_fwd;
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

    s[S_VIS_DIST] = vis.distance;
    s[S_VIS_ANG] = vis.rel_angle / kPi;
    s[S_VIS_PITCH] = vis.rel_pitch / (0.5f * kPi);
    s[S_VIS_R] = vis.color_r;
    s[S_VIS_G] = vis.color_g;
    s[S_VIS_B] = vis.color_b;
    s[S_VIS_CLASS] = static_cast<float>(vis.target_class);

    s[S_TOUCH_ENT] = (pool_.touched_entity[i] != 0U) ? 1.0f : 0.0f;
    s[S_LATCH] = static_cast<float>(pool_.latch_type[i]);

    const float clk = static_cast<float>(pool_.age_ticks[i]) * 0.05f;
    s[S_CLOCK_SIN] = std::sin(clk);
    s[S_CLOCK_COS] = std::cos(clk);
    return s;
}

VisionReading Simulation::compute_entity_vision(
    uint32_t i,
    float cos_a,
    float sin_a,
    const std::array<float, kMaxBodyCells>& cell_wx_i,
    const std::array<float, kMaxBodyCells>& cell_wy_i
) const noexcept {
    VisionReading vis{};
    const BodyBlueprint& bp_i = pool_.blueprint[i];
    const BodyState& body_i = pool_.body[i];
    const uint8_t ent_flags = pool_.flags[i];
    const bool is_spore = (ent_flags & kEntityFlagSpore) != 0U;
    const bool is_dormant = (ent_flags & kEntityFlagDormant) != 0U;
    const float eye_base_range = config_.eye_vision_range;
    const uint8_t eye_cnt = body_i.type_counts[static_cast<uint8_t>(CellType::Eye)];
    if (eye_cnt == 0U || is_spore || !(eye_base_range > 0.0f)) {
        return vis;
    }

    const float world_w = config_.world_width;
    const float world_h = config_.world_height;
    const Topology topo = config_.topology;
    const float cos_half_fov = std::cos(config_.eye_half_fov);
    const float ray_step = std::max(2.0f, 0.5f * std::min(fields_.cell_width(), fields_.cell_height()));
    constexpr float kInvSqrt3 = 0.5773502691896258f;

    const float* xs = pool_.x.data();
    const float* ys = pool_.y.data();
    const float* radii = pool_.radius.data();
    const float px = xs[i];
    const float py = ys[i];
    const float ang = pool_.yaw[i];
    const float r_i = radii[i];
    const uint32_t bp_cnt_i = bp_i.count;

    const float max_range = eye_base_range * (is_dormant ? 0.25f : 1.0f);
    float best_eye_dist = max_range + 1.0f;

    auto ray_blocked_by_rock = [&](float ox, float oy, float rdx, float rdy, float dist_lim) noexcept -> bool {
        for (float d = ray_step; d < dist_lim; d += ray_step) {
            const float rx = ox + rdx * d;
            const float ry = oy + rdy * d;
            if (topo == Topology::Bounded &&
                (rx < 0.0f || rx >= world_w || ry < 0.0f || ry >= world_h)) {
                return true;
            }
            if (fields_.is_rock_at(rx, ry)) {
                return true;
            }
        }
        if (dist_lim > 0.0f) {
            const float rx = ox + rdx * dist_lim;
            const float ry = oy + rdy * dist_lim;
            if (topo == Topology::Bounded &&
                (rx < 0.0f || rx >= world_w || ry < 0.0f || ry >= world_h)) {
                return true;
            }
            if (fields_.is_rock_at(rx, ry)) {
                return true;
            }
        }
        return false;
    };

    struct EyeDesc {
        float off_x;
        float off_y;
        float dir_x;
        float dir_y;
    };
    std::array<EyeDesc, kMaxBodyCells> eyes{};
    uint32_t num_eyes = 0;

    const auto& rock_arr = fields_.rock_mask();
    const auto& detr_arr = fields_.detritus();
    const uint32_t fg_w = fields_.width();

    for (uint32_t k = 0; k < bp_cnt_i; ++k) {
        if (!body_i.is_segment_grown(k) || bp_i.segments[k].type != OrganType::Eye) {
            continue;
        }
        const Vec3 lf = body_i.poses[k].local_orient.forward();
        const float lxy_len = std::sqrt(lf.x * lf.x + lf.y * lf.y);
        const Vec2 local_dir = (lxy_len > 1e-4f) ? Vec2{lf.x / lxy_len, lf.y / lxy_len} : Vec2{1.0f, 0.0f};
        const Vec2 world_dir = local_to_world_offset(local_dir.x, local_dir.y, cos_a, sin_a);
        const float ex = px + cell_wx_i[k];
        const float ey = py + cell_wy_i[k];
        const float eye_rel_ang = wrap_angle(std::atan2(local_dir.y, local_dir.x));

        float rock_d = max_range + 1.0f;
        float food_d = max_range + 1.0f;
        float food_contrast = 0.0f;
        for (float d = ray_step; d <= max_range; d += ray_step) {
            const float rx = ex + world_dir.x * d;
            const float ry = ey + world_dir.y * d;
            if (topo == Topology::Bounded &&
                (rx < 0.0f || rx >= world_w || ry < 0.0f || ry >= world_h)) {
                rock_d = d;
                break;
            }
            int rgx = 0;
            int rgy = 0;
            fields_.world_to_grid(rx, ry, rgx, rgy);
            const size_t ridx = static_cast<size_t>(rgy) * fg_w + static_cast<size_t>(rgx);
            if (rock_arr[ridx] != 0U) {
                rock_d = d;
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
                if (d <= eff_food_range) {
                    food_d = d;
                    food_contrast = fc;
                }
            }
        }

        eyes[num_eyes++] = {cell_wx_i[k], cell_wy_i[k], world_dir.x, world_dir.y};

        if (food_d < rock_d && food_d <= max_range && food_d < best_eye_dist) {
            best_eye_dist = food_d;
            vis.distance = std::clamp(food_d / max_range, 0.0f, 1.0f);
            vis.rel_angle = eye_rel_ang;
            vis.color_r = 0.55f;
            vis.color_g = 0.32f;
            vis.color_b = 0.16f;
            vis.contrast = food_contrast;
            vis.target_class = VisionTargetClass::Food;
            vis.target_dense = EntityHandle::kInvalidSlot;
        } else if (rock_d <= max_range && rock_d < best_eye_dist) {
            best_eye_dist = rock_d;
            vis.distance = std::clamp(rock_d / max_range, 0.0f, 1.0f);
            vis.rel_angle = eye_rel_ang;
            vis.color_r = 0.30f;
            vis.color_g = 0.28f;
            vis.color_b = 0.26f;
            vis.contrast = 0.5f;
            vis.target_class = VisionTargetClass::Rock;
            vis.target_dense = EntityHandle::kInvalidSlot;
        }
    }

    spatial_hash_.query_circle(
        px, py, max_range + r_i, xs, ys, radii, true,
        [&](uint32_t j, float dx, float dy, float /*dist_sq*/) {
            if (j == i) {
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
            const float contrast = std::clamp(
                std::sqrt(dr_c * dr_c + dg_c * dg_c + db_c * db_c) * kInvSqrt3,
                0.0f, 1.0f
            );
            const float eff_range = max_range * (0.25f + 0.75f * contrast);

            for (uint32_t e = 0; e < num_eyes; ++e) {
                const float edx = dx - eyes[e].off_x;
                const float edy = dy - eyes[e].off_y;
                const float center_d_sq = edx * edx + edy * edy;
                if (center_d_sq <= 1e-6f) {
                    continue;
                }
                const float center_d = std::sqrt(center_d_sq);
                const float surface_d = std::max(0.0f, center_d - radii[j]);
                if (surface_d > eff_range) {
                    continue;
                }
                if (surface_d > best_eye_dist ||
                    (surface_d == best_eye_dist && j >= vis.target_dense)) {
                    continue;
                }
                const float inv_cd = 1.0f / center_d;
                const float dir_x = edx * inv_cd;
                const float dir_y = edy * inv_cd;
                const float cos_ang = dir_x * eyes[e].dir_x + dir_y * eyes[e].dir_y;
                if (cos_ang < cos_half_fov) {
                    continue;
                }
                if (ray_blocked_by_rock(px + eyes[e].off_x, py + eyes[e].off_y, dir_x, dir_y, surface_d)) {
                    continue;
                }

                best_eye_dist = surface_d;
                vis.distance = std::clamp(surface_d / max_range, 0.0f, 1.0f);
                const float world_ang = std::atan2(edy, edx);
                vis.rel_angle = wrap_angle(world_ang - ang);
                vis.color_r = tr_c;
                vis.color_g = tg_c;
                vis.color_b = tb_c;
                vis.contrast = contrast;
                vis.target_class = ((pool_.flags[j] & kEntityFlagSpore) != 0U)
                    ? VisionTargetClass::Spore
                    : VisionTargetClass::Creature;
                vis.target_dense = j;
            }
        }
    );
    return vis;
}

bool Simulation::evaluate_entity_gp_debug(uint32_t dense_idx, GpVmDebugState& out) const noexcept {
    if (dense_idx >= pool_.count()) {
        return false;
    }
    const float px = pool_.x[dense_idx];
    const float py = pool_.y[dense_idx];
    const float ang = pool_.yaw[dense_idx];
    const float cos_a = std::cos(ang);
    const float sin_a = std::sin(ang);
    const float lx_u = -sin_a;
    const float ly_u = cos_a;
    const float look_ahead = std::max(fields_.cell_width(), fields_.cell_height()) * 1.25f;

    // Sample live environmental fields, neighbor count, and Eye vision without mutating pool_
    // so live GP inspection works identically before step(), after step(), and right after .ccworld reload.
    std::array<float, kMaxBodySegments> cell_wx{};
    std::array<float, kMaxBodySegments> cell_wy{};
    const BodyBlueprint& bp = pool_.blueprint[dense_idx];
    const BodyState& body = pool_.body[dense_idx];
    for (uint32_t a = 0; a < bp.count; ++a) {
        if (body.is_segment_grown(a)) {
            const Vec3 lm = body.poses[a].local_mid();
            const Vec2 w = local_to_world_offset(lm.x, lm.y, cos_a, sin_a);
            cell_wx[a] = w.x;
            cell_wy[a] = w.y;
        }
    }

    uint32_t nb_count = 0U;
    const float sensor_r = config_.sensor_radius;
    if (sensor_r > 0.0f) {
        const float* xs = pool_.x.data();
        const float* ys = pool_.y.data();
        const float* radii = pool_.radius.data();
        spatial_hash_.query_circle(
            px, py, sensor_r, xs, ys, radii, true,
            [&](uint32_t j, float /*dx*/, float /*dy*/, float dist_sq) {
                if (j == dense_idx) {
                    return;
                }
                const float sense_lim = sensor_r + radii[j];
                if (dist_sq <= sense_lim * sense_lim) {
                    ++nb_count;
                }
            }
        );
    }

    const VisionReading vis = compute_entity_vision(dense_idx, cos_a, sin_a, cell_wx, cell_wy);
    const Vec2 flow = fields_.sample_flow(px, py);
    const std::array<Vec2, 3> pgrad = {{
        fields_.sample_pheromone_gradient(0, px, py),
        fields_.sample_pheromone_gradient(1, px, py),
        fields_.sample_pheromone_gradient(2, px, py),
    }};
    const PhysiologyTraits& tr = pool_.traits[dense_idx];

    std::array<float, kGpSensorCount> sensors{};
    sensors[S_ENERGY] = pool_.energy[dense_idx] / std::max(pool_.max_energy[dense_idx], 1e-4f);
    sensors[S_HP] = pool_.hp[dense_idx] / std::max(pool_.max_hp[dense_idx], 1e-4f);
    sensors[S_OXYGEN] = pool_.oxygen[dense_idx];
    sensors[S_HYDRATION] = pool_.hydration[dense_idx];
    sensors[S_TOXIN] = std::min(5.0f, pool_.toxin_load[dense_idx] * 0.05f);
    sensors[S_SUN] = fields_.sample_sunlight(px, py);
    sensors[S_TEMP_DIFF] = (fields_.sample_temperature(px, py) - tr.temp_preference) * 0.05f;
    sensors[S_NUTRIENT] = fields_.sample_nutrient(px, py);
    sensors[S_PLANT] = fields_.sample_plant(px, py);
    sensors[S_DETRITUS] = fields_.sample_detritus(px, py);

    const float depth_scale = std::max(config_.terrain_height_scale, 1.0f);
    const float probe_x = px + cos_a * look_ahead;
    const float probe_y = py + sin_a * look_ahead;
    const bool wall_ahead = (config_.topology == Topology::Bounded) &&
        (probe_x < 0.0f || probe_x >= config_.world_width ||
         probe_y < 0.0f || probe_y >= config_.world_height);
    const bool rock_ahead = wall_ahead || fields_.is_rock_at(probe_x, probe_y);
    const float h_here = fields_.sample_height(px, py);
    const float h_ahead = wall_ahead ? (h_here + look_ahead) : fields_.sample_height(probe_x, probe_y);
    sensors[S_WATER_DEPTH] = std::clamp(fields_.sample_water_depth(px, py) / depth_scale, -2.0f, 2.0f);
    sensors[S_SLOPE_FWD] = (pool_.touched_rock[dense_idx] != 0U || rock_ahead)
        ? 1.0f
        : std::clamp((h_ahead - h_here) / std::max(look_ahead, 1.0f), -2.0f, 2.0f);
    sensors[S_PITCH] = pool_.pitch[dense_idx];
    sensors[S_LIMB_CONTACT] = pool_.limb_contact_frac[dense_idx];

    sensors[S_FLOW_FWD] = (flow.x * cos_a + flow.y * sin_a) * 0.05f;
    sensors[S_FLOW_LAT] = (flow.x * lx_u + flow.y * ly_u) * 0.05f;
    sensors[S_PHERO0] = fields_.sample_pheromone(0, px, py);
    sensors[S_PHERO1] = fields_.sample_pheromone(1, px, py);
    sensors[S_PHERO2] = fields_.sample_pheromone(2, px, py);
    sensors[S_P0_LAT] = pgrad[0].x * lx_u + pgrad[0].y * ly_u;
    sensors[S_P1_LAT] = pgrad[1].x * lx_u + pgrad[1].y * ly_u;
    sensors[S_VIS_DIST] = vis.distance;
    sensors[S_VIS_ANG] = vis.rel_angle / kPi;
    sensors[S_VIS_PITCH] = vis.rel_pitch / (0.5f * kPi);
    sensors[S_VIS_R] = vis.color_r;
    sensors[S_VIS_G] = vis.color_g;
    sensors[S_VIS_B] = vis.color_b;
    sensors[S_VIS_CLASS] = static_cast<float>(vis.target_class);

    sensors[S_TOUCH_ENT] = (pool_.touched_entity[dense_idx] != 0U) ? 1.0f : 0.0f;
    sensors[S_LATCH] = static_cast<float>(pool_.latch_type[dense_idx]);
    (void)nb_count;

    const float clk = static_cast<float>(pool_.age_ticks[dense_idx]) * 0.05f;
    sensors[S_CLOCK_SIN] = std::sin(clk);
    sensors[S_CLOCK_COS] = std::cos(clk);

    auto mem_copy = pool_.brain_mem[dense_idx];
    std::array<float, kGpOutputCount> outputs{};
    (void)execute_gp_program(pool_.brain[dense_idx], sensors, mem_copy, outputs, &out);
    return true;
}

void Simulation::step() {
    spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
    phase1_parallel_compute();
    phase2_ordered_commit();
    run_abiogenesis_floor();
    ++tick_;
    fields_.step(tick_, config_.dt, &thread_pool_);
}

void Simulation::step_n(uint64_t steps) {
    for (uint64_t s = 0; s < steps; ++s) {
        step();
    }
}

void Simulation::phase1_parallel_compute() {
    const uint32_t count = pool_.count();
    if (count == 0U) {
        return;
    }

    const float sensor_r = config_.sensor_radius;
    const float flow_drag = config_.flow_drag;
    const float look_ahead = std::max(fields_.cell_width(), fields_.cell_height()) * 1.25f;

    const float* xs = pool_.x.data();
    const float* ys = pool_.y.data();
    const float* radii = pool_.radius.data();

    thread_pool_.parallel_for(0, count, 64, [&](size_t begin, size_t end) {
        for (size_t idx_s = begin; idx_s < end; ++idx_s) {
            const uint32_t i = static_cast<uint32_t>(idx_s);
            const float px = xs[i];
            const float py = ys[i];
            const float ang = pool_.yaw[i];
            const float cos_a = std::cos(ang);
            const float sin_a = std::sin(ang);
            const float r_i = radii[i];
            const uint8_t ent_flags = pool_.flags[i];
            const bool is_spore = (ent_flags & kEntityFlagSpore) != 0U;
            const bool manual_ctrl = (ent_flags & kEntityFlagManualControl) != 0U;

            const BodyBlueprint& bp_i = pool_.blueprint[i];
            const BodyState& body_i = pool_.body[i];

            // 1. Sample environmental fields (read-only).
            const float sun = fields_.sample_sunlight(px, py);
            const float temp = fields_.sample_temperature(px, py);
            const float nutr = fields_.sample_nutrient(px, py);
            const float plant = fields_.sample_plant(px, py);
            const float detr = fields_.sample_detritus(px, py);
            const Vec2 flow = fields_.sample_flow(px, py);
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
            pool_.sensed_flow_x[i] = flow.x;
            pool_.sensed_flow_y[i] = flow.y;
            pool_.sensed_pheromone_0[i] = p0;
            pool_.sensed_pheromone_1[i] = p1;
            pool_.sensed_pheromone_2[i] = p2;
            pool_.sensed_pheromone_grad[i] = {grad_p0, grad_p1, grad_p2};

            // Precompute world-relative segment midpoints and collision radii for entity i once.
            std::array<float, kMaxBodySegments> cell_wx_i{};
            std::array<float, kMaxBodySegments> cell_wy_i{};
            std::array<float, kMaxBodySegments> seg_r_i{};
            const uint32_t bp_cnt_i = bp_i.count;
            for (uint32_t a = 0; a < bp_cnt_i; ++a) {
                if (body_i.is_segment_grown(a)) {
                    const Vec3 lm = body_i.poses[a].local_mid();
                    const Vec2 w = local_to_world_offset(lm.x, lm.y, cos_a, sin_a);
                    cell_wx_i[a] = w.x;
                    cell_wy_i[a] = w.y;
                    seg_r_i[a] = (bp_cnt_i == 1U) ? body_i.bounding_radius : segment_bounding_radius(bp_i.segments[a]);
                }
            }

            // 2. Spatial neighbor broadphase + narrowphase hex-cell contact detection (j > i).
            float best_dist_sq = std::numeric_limits<float>::infinity();
            uint32_t best_nb = EntityHandle::kInvalidSlot;
            uint32_t nb_count = 0U;

            CellContact* my_contacts = contacts_.data() + static_cast<size_t>(i) * kMaxContactsPerEntity;
            uint32_t my_contact_cnt = 0U;

            const float query_r = std::max(sensor_r, r_i);
            spatial_hash_.query_circle(
                px, py, query_r, xs, ys, radii, true,
                [&](uint32_t j, float dx, float dy, float dist_sq) {
                    if (j == i) {
                        return;
                    }
                    const float sense_lim = sensor_r + radii[j];
                    if (sensor_r > 0.0f && dist_sq <= sense_lim * sense_lim) {
                        ++nb_count;
                        if (dist_sq < best_dist_sq ||
                            (dist_sq == best_dist_sq && j < best_nb)) {
                            best_dist_sq = dist_sq;
                            best_nb = j;
                        }
                    }

                    // Narrowphase hex-cell contact check (test each unordered pair once: j > i).
                    if (j <= i) {
                        return;
                    }
                    const float bound_sum = r_i + radii[j];
                    if (dist_sq >= bound_sum * bound_sum) {
                        return;
                    }

                    const BodyBlueprint& bp_j = pool_.blueprint[j];
                    const BodyState& body_j = pool_.body[j];
                    const float cos_b = std::cos(pool_.yaw[j]);
                    const float sin_b = std::sin(pool_.yaw[j]);

                    std::array<float, kMaxBodySegments> cell_wx_j{};
                    std::array<float, kMaxBodySegments> cell_wy_j{};
                    std::array<float, kMaxBodySegments> seg_r_j{};
                    const uint32_t bp_cnt_j = bp_j.count;
                    for (uint32_t b = 0; b < bp_cnt_j; ++b) {
                        if (body_j.is_segment_grown(b)) {
                            const Vec3 lm = body_j.poses[b].local_mid();
                            const Vec2 w = local_to_world_offset(lm.x, lm.y, cos_b, sin_b);
                            cell_wx_j[b] = w.x;
                            cell_wy_j[b] = w.y;
                            seg_r_j[b] = (bp_cnt_j == 1U) ? body_j.bounding_radius : segment_bounding_radius(bp_j.segments[b]);
                        }
                    }

                    std::array<CellContact, kMaxContactsPerPair> pair_contacts{};
                    uint32_t pair_cnt = 0U;

                    for (uint32_t a = 0; a < bp_cnt_i; ++a) {
                        if (!body_i.is_segment_grown(a)) {
                            continue;
                        }
                        const float ax = cell_wx_i[a];
                        const float ay = cell_wy_i[a];
                        const float ra = seg_r_i[a];
                        for (uint32_t b = 0; b < bp_cnt_j; ++b) {
                            if (!body_j.is_segment_grown(b)) {
                                continue;
                            }
                            const float rb = seg_r_j[b];
                            const float cell_sum = ra + rb;
                            const float cell_sum_sq = cell_sum * cell_sum;
                            const float bx = dx + cell_wx_j[b];
                            const float by = dy + cell_wy_j[b];
                            const float cdx = bx - ax;
                            const float cdy = by - ay;
                            const float cdist_sq = cdx * cdx + cdy * cdy;
                            if (cdist_sq >= cell_sum_sq) {
                                continue;
                            }

                            float nx_c = 1.0f;
                            float ny_c = 0.0f;
                            float pen = cell_sum;
                            if (cdist_sq > 1e-8f) {
                                const float cdist = std::sqrt(cdist_sq);
                                const float inv_cd = 1.0f / cdist;
                                nx_c = cdx * inv_cd;
                                ny_c = cdy * inv_cd;
                                pen = cell_sum - cdist;
                            } else {
                                nx_c = (pool_.id[i] < pool_.id[j]) ? 1.0f : -1.0f;
                                ny_c = 0.0f;
                            }

                            const float contact_off_a = ra - 0.5f * pen;
                            const float contact_off_b = rb - 0.5f * pen;
                            CellContact c{};
                            c.other_dense = j;
                            c.cell_a = static_cast<uint8_t>(a);
                            c.cell_b = static_cast<uint8_t>(b);
                            c.nx = nx_c;
                            c.ny = ny_c;
                            c.penetration = pen;
                            c.rel_ax = ax + nx_c * contact_off_a;
                            c.rel_ay = ay + ny_c * contact_off_a;
                            c.rel_bx = cell_wx_j[b] - nx_c * contact_off_b;
                            c.rel_by = cell_wy_j[b] - ny_c * contact_off_b;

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

            pool_.nearest_dist_sq[i] = best_dist_sq;
            pool_.nearest_neighbor_dense[i] = best_nb;
            pool_.neighbor_count[i] = nb_count;

            // 3. Eye / Sensor directional vision ray/cone with biome background contrast & per-target LOS rock occlusion.
            pool_.vision[i] = compute_entity_vision(i, cos_a, sin_a, cell_wx_i, cell_wy_i);

            // 4. Linear GP Register-Based Bytecode VM execution (skipped when manual override is set).
            ActuatorState act = pool_.actuators[i];
            if (!manual_ctrl) {
                if (!is_spore && pool_.brain[i].length > 0U) {
                    const auto sensors = build_sensor_inputs(i, cos_a, sin_a, look_ahead);
                    std::array<float, kGpOutputCount> outputs{};
                    (void)execute_gp_program(pool_.brain[i], sensors, pool_.brain_mem[i], outputs);
                    act = actuators_from_gp_outputs(outputs);
                } else {
                    act = ActuatorState{};
                }
                pool_.actuators[i] = act;
            }

            // Sanitize actuators (protects against manual control NaNs / out-of-range inputs).
            const float raw_drive = (std::abs(act.gait_drive) > 1e-6f || !manual_ctrl) ? act.gait_drive : act.thrust;
            const float thrust_cmd = clamp_finite(raw_drive, -1.0f, 1.0f);
            const float turn_cmd = clamp_finite(act.turn, -1.0f, 1.0f);
            const bool eff_dormant = (!is_spore) && act.want_dormant;

            // 5. Muscle / Limb directional thrust & rotational torque relative to CoM.
            // (Active coloration is committed in Phase 2 so Phase 1 Eyes read immutable snapshot RGB.)
            float fx = 0.0f;
            float fy = 0.0f;
            float tau = 0.0f;
            float m_burn = 0.0f;

            if (!eff_dormant && !is_spore && body_i.type_counts[static_cast<uint8_t>(OrganType::Muscle)] > 0U) {
                const float side_thresh = 0.5f;
                for (uint32_t k = 0; k < bp_cnt_i; ++k) {
                    if (!body_i.is_segment_grown(k) || bp_i.segments[k].type != OrganType::Muscle) {
                        continue;
                    }
                    const Vec3 lm = body_i.poses[k].local_mid();
                    const float lx = lm.x;
                    const float ly = lm.y;
                    float eff_drive = thrust_cmd;
                    if (std::abs(ly) > side_thresh && std::abs(turn_cmd) > 1e-4f) {
                        const float side_bias = (ly > 0.0f) ? -0.6f : 0.6f;
                        eff_drive = std::clamp(thrust_cmd + turn_cmd * side_bias, -1.0f, 1.0f);
                    }

                    const Vec3 lf = body_i.poses[k].local_orient.forward();
                    const float lxy_len = std::sqrt(lf.x * lf.x + lf.y * lf.y);
                    const Vec2 local_dir = (lxy_len > 1e-4f) ? Vec2{lf.x / lxy_len, lf.y / lxy_len} : Vec2{1.0f, 0.0f};
                    const float lfx = local_dir.x * eff_drive * config_.muscle_thrust_force;
                    const float lfy = local_dir.y * eff_drive * config_.muscle_thrust_force;

                    const Vec2 world_f = local_to_world_offset(lfx, lfy, cos_a, sin_a);
                    fx += world_f.x;
                    fy += world_f.y;

                    tau += (lx * lfy - ly * lfx) + turn_cmd * config_.muscle_steer_torque;
                    m_burn += (std::abs(eff_drive) + 0.4f * std::abs(turn_cmd)) * config_.muscle_energy_cost;
                }
            }

            // 7. Ambient water current coupling (spores ride currents strongly).
            const float flow_couple = is_spore ? (flow_drag * 1.5f) : flow_drag;
            fx += (flow.x - pool_.vx[i]) * flow_couple * pool_.mass[i];
            fy += (flow.y - pool_.vy[i]) * flow_couple * pool_.mass[i];

            pool_.force_x[i] = fx;
            pool_.force_y[i] = fy;
            pool_.torque_yaw[i] = tau;
            pool_.muscle_energy_burn[i] = m_burn;

            // Mirror pheromone emission intent into legacy scratch fields for inspectability.
            pool_.emit_pheromone_0[i] = clamp_finite(act.pheromone_emit[0], 0.0f, 1.0f);
            pool_.emit_pheromone_1[i] = clamp_finite(act.pheromone_emit[1], 0.0f, 1.0f);
            pool_.emit_pheromone_2[i] = clamp_finite(act.pheromone_emit[2], 0.0f, 1.0f);
        }
    });
}

void Simulation::apply_cell_combat(
    uint32_t attacker,
    uint8_t att_cell,
    uint32_t defender,
    uint8_t def_cell,
    float nx_att_to_def,
    float ny_att_to_def,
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

    const SegmentGene& att_gene = pool_.blueprint[attacker].segments[att_cell];
    const SegmentGene& def_gene = pool_.blueprint[defender].segments[def_cell];
    const OrganSpec& def_spec = organ_spec(def_gene.type);
    const float dmg_mult = 1.0f - def_spec.damage_reduction;
    const ActuatorState& att_act = pool_.actuators[attacker];
    const PhysiologyTraits& att_tr = pool_.traits[attacker];
    const PhysiologyTraits& def_tr = pool_.traits[defender];

    if (att_gene.type == OrganType::Spike) {
        const float cos_a = std::cos(pool_.yaw[attacker]);
        const float sin_a = std::sin(pool_.yaw[attacker]);
        const Vec3 lf = pool_.body[attacker].poses[att_cell].local_orient.forward();
        const float lxy = std::sqrt(lf.x * lf.x + lf.y * lf.y);
        const Vec2 local_dir = (lxy > 1e-4f) ? Vec2{lf.x / lxy, lf.y / lxy} : Vec2{1.0f, 0.0f};
        const Vec2 world_dir = local_to_world_offset(local_dir.x, local_dir.y, cos_a, sin_a);
        const float align = std::clamp(world_dir.x * nx_att_to_def + world_dir.y * ny_att_to_def, 0.2f, 1.0f);

        const float mass_scale = std::sqrt(std::max(0.25f, pool_.mass[attacker]));
        const float raw_dmg = (config_.spike_base_damage + closing_speed * config_.spike_velocity_damage) *
                              mass_scale * align * std::min(1.0f, dt * 12.0f + 0.25f);
        const float final_dmg = raw_dmg * dmg_mult;
        if (final_dmg > 0.0f) {
            pool_.body[defender].segment_hp[def_cell] =
                std::max(0.0f, pool_.body[defender].segment_hp[def_cell] - final_dmg);
            body_dirty_[defender] = 1U;
        }
    } else if (att_gene.type == OrganType::Mouth) {
        const float ingest = clamp_finite(att_act.ingest, 0.0f, 1.0f);
        if (ingest > 0.05f) {
            const float carn_eff = 0.20f + 0.80f * att_tr.diet;
            const float raw_bite = config_.mouth_bite_rate * ingest * carn_eff * dt;
            const float final_bite = raw_bite * dmg_mult;
            const float before_hp = pool_.body[defender].segment_hp[def_cell];
            const float dealt = std::min(before_hp, final_bite);
            if (dealt > 0.0f) {
                pool_.body[defender].segment_hp[def_cell] = before_hp - dealt;
                body_dirty_[defender] = 1U;
                pool_.energy[attacker] = std::min(
                    pool_.max_energy[attacker],
                    pool_.energy[attacker] + dealt * config_.mouth_bite_energy_gain * carn_eff
                );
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
    } else if (att_gene.type == CellType::Grip) {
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
    const uint32_t count = pool_.count();
    if (count == 0U) {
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

    std::fill(body_dirty_.begin(), body_dirty_.begin() + count, 0U);
    std::fill(mated_this_tick_.begin(), mated_this_tick_.begin() + count, 0U);
    std::fill(sep_dx_.begin(), sep_dx_.begin() + count, 0.0f);
    std::fill(sep_dy_.begin(), sep_dy_.begin() + count, 0.0f);
    pending_births_.clear();

    // Commit dormancy flag from Phase 1 actuators up-front so Steps 2A, 2C, and 2D
    // all observe a single consistent dormancy state (regardless of enable_ecology).
    for (uint32_t i = 0; i < count; ++i) {
        pool_.touched_rock[i] = 0U;
        pool_.touched_entity[i] = 0U;
        if ((pool_.flags[i] & kEntityFlagSpore) == 0U) {
            if (pool_.actuators[i].want_dormant) {
                pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] | kEntityFlagDormant);
            } else {
                pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] & ~kEntityFlagDormant);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 2A: Pairwise rigid-body hex-cell collision impulses & cell combat.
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
                    (pool_.count() + pending_births_.size()) < pool_.capacity()) {
                    const float sex_scale = config_.sexual_energy_cost_scale;
                    // mating_preference [0..1] smoothly biases sexual energy readiness around neutral 0.50.
                    const float sex_bias_i = 1.0f - 0.20f * (pool_.traits[i].mating_preference - 0.5f);
                    const float sex_bias_j = 1.0f - 0.20f * (pool_.traits[j].mating_preference - 0.5f);
                    const float req_i = std::max(
                        config_.repro_min_energy * sex_scale * sex_bias_i,
                        pool_.max_energy[i] * pool_.traits[i].repro_energy_ratio * sex_scale * sex_bias_i
                    );
                    const float req_j = std::max(
                        config_.repro_min_energy * sex_scale * sex_bias_j,
                        pool_.max_energy[j] * pool_.traits[j].repro_energy_ratio * sex_scale * sex_bias_j
                    );
                    if (pool_.energy[i] >= req_i && pool_.energy[j] >= req_j) {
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
                            if (compute_genome_distance(ga, gb) <= config_.mating_distance_threshold) {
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
                                            pb.desc.yaw = mate_rng.uniform_f32(-kPi, kPi);
                                            pb.desc.vx = 0.5f * (pool_.vx[i] + pool_.vx[j]);
                                            pb.desc.vy = 0.5f * (pool_.vy[i] + pool_.vy[j]);
                                            pb.desc.omega_yaw = 0.0f;
                                            pb.desc.species_id = primary_sid;
                                            pb.desc.flags = kEntityFlagAlive;
                                            pb.desc.use_blueprint = true;
                                            pb.desc.blueprint = child_g.blueprint;
                                            pb.desc.use_program = true;
                                            pb.desc.program = child_g.program;
                                            pb.desc.generation = std::max(pool_.generation[i], pool_.generation[j]) + 1U;
                                            pb.desc.initial_grown_segments = 1U;
                                            pb.desc.drag_scale = config_.linear_drag;
                                            pb.desc.traits = child_g.traits;
                                            pb.desc.use_traits_color = true;
                                            pb.desc.parent_id = primary_is_i ? pool_.id[i] : pool_.id[j];
                                            pb.desc.energy = (share_i + share_j) * 0.92f;
                                            pb.desc.biomass = child_bio;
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

                for (uint32_t m = k; m < group_end; ++m) {
                    const CellContact& c = slots[m];
                    if (!pool_.body[i].is_cell_grown(c.cell_a) || !pool_.body[j].is_cell_grown(c.cell_b)) {
                        continue;
                    }

                    pool_.touched_entity[i] = 1U;
                    pool_.touched_entity[j] = 1U;

                    // Contact point velocities: v_p = v + omega x r.
                    const float vax = pool_.vx[i] - pool_.omega_yaw[i] * c.rel_ay;
                    const float vay = pool_.vy[i] + pool_.omega_yaw[i] * c.rel_ax;
                    const float vbx = pool_.vx[j] - pool_.omega_yaw[j] * c.rel_by;
                    const float vby = pool_.vy[j] + pool_.omega_yaw[j] * c.rel_bx;

                    const float rv_n = (vbx - vax) * c.nx + (vby - vay) * c.ny;
                    const float closing_speed = std::max(0.0f, -rv_n);

                    if (!latched_pair) {
                        const float inv_mi = pool_.inv_mass[i];
                        const float inv_mj = pool_.inv_mass[j];
                        const float inv_ii = pool_.inv_inertia[i];
                        const float inv_ij = pool_.inv_inertia[j];

                        if (rv_n < 0.0f) {
                            const float rn_a = c.rel_ax * c.ny - c.rel_ay * c.nx;
                            const float rn_b = c.rel_bx * c.ny - c.rel_by * c.nx;
                            const float denom = inv_mi + inv_mj + rn_a * rn_a * inv_ii + rn_b * rn_b * inv_ij;
                            if (denom > 1e-6f) {
                                const float j_imp = -(1.0f + restitution) * rv_n / denom;
                                const float imp_x = j_imp * c.nx;
                                const float imp_y = j_imp * c.ny;

                                pool_.vx[i] -= imp_x * inv_mi;
                                pool_.vy[i] -= imp_y * inv_mi;
                                pool_.omega_yaw[i] -= rn_a * j_imp * inv_ii;

                                pool_.vx[j] += imp_x * inv_mj;
                                pool_.vy[j] += imp_y * inv_mj;
                                pool_.omega_yaw[j] += rn_b * j_imp * inv_ij;
                            }
                        }

                        if (c.penetration > best_pen) {
                            best_pen = c.penetration;
                            best_nx = c.nx;
                            best_ny = c.ny;
                        }
                    }

                    // Symmetric per-cell combat & interaction resolution (skipped while mating).
                    if (!mated_pair) {
                        apply_cell_combat(i, c.cell_a, j, c.cell_b, c.nx, c.ny, closing_speed, dt);
                        apply_cell_combat(j, c.cell_b, i, c.cell_a, -c.nx, -c.ny, closing_speed, dt);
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
                        sep_dx_[j] += best_nx * corr * inv_mj;
                        sep_dy_[j] += best_ny * corr * inv_mj;
                    }
                }
            }

            k = group_end;
        }
    }

    // Apply bounded per-entity positional separation (prevents multi-contact overshoot / tunneling).
    constexpr float kMaxSepPerTick = 1.5f;
    constexpr float kMaxSepSq = kMaxSepPerTick * kMaxSepPerTick;
    for (uint32_t i = 0; i < count; ++i) {
        float sdx = sep_dx_[i];
        float sdy = sep_dy_[i];
        const float mag_sq = sdx * sdx + sdy * sdy;
        if (mag_sq <= 1e-10f) {
            continue;
        }
        if (mag_sq > kMaxSepSq) {
            const float scale = kMaxSepPerTick / std::sqrt(mag_sq);
            sdx *= scale;
            sdy *= scale;
        }
        const float sep_x = apply_topology_coord(pool_.x[i] + sdx, world_w, topo);
        const float sep_y = apply_topology_coord(pool_.y[i] + sdy, world_h, topo);
        if (!fields_.is_rock_at(sep_x, sep_y)) {
            pool_.x[i] = sep_x;
            pool_.y[i] = sep_y;
        }
    }

    // ------------------------------------------------------------------------
    // Step 2B: Cell severing, disconnection pruning & CoM physics recompute.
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
            if (d_com.x * d_com.x + d_com.y * d_com.y > 1e-8f) {
                const Vec2 world_shift = local_to_world_offset(
                    d_com.x, d_com.y, std::cos(pool_.yaw[i]), std::sin(pool_.yaw[i])
                );
                const float cand_x = apply_topology_coord(pool_.x[i] + world_shift.x, world_w, topo);
                const float cand_y = apply_topology_coord(pool_.y[i] + world_shift.y, world_h, topo);
                if (!fields_.is_rock_at(cand_x, cand_y)) {
                    pool_.x[i] = cand_x;
                    pool_.y[i] = cand_y;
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
    // Step 2C: Resolve active Grip latches (Host parasite siphon & Rock anchor).
    // ------------------------------------------------------------------------
    for (uint32_t i = 0; i < count; ++i) {
        const LatchType lt = pool_.latch_type[i];
        if (lt == LatchType::None) {
            continue;
        }
        const bool is_dead = (pool_.flags[i] & kEntityFlagPendingDeath) != 0U;
        const bool is_dormant = (pool_.flags[i] & kEntityFlagDormant) != 0U;
        const bool want_latch = clamp_finite(pool_.actuators[i].latch, 0.0f, 1.0f) > 0.5f;
        const uint8_t lcell = pool_.latch_local_cell[i];
        const bool grip_valid = !is_dead && !is_dormant && want_latch &&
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

            const Vec3 p_lm = pool_.body[i].poses[lcell].local_mid();
            const Vec3 h_lm = pool_.body[h].poses[hcell].local_mid();
            const Vec2 p_off = local_to_world_offset(
                p_lm.x, p_lm.y,
                std::cos(pool_.yaw[i]), std::sin(pool_.yaw[i])
            );
            const Vec2 h_off = local_to_world_offset(
                h_lm.x, h_lm.y,
                std::cos(pool_.yaw[h]), std::sin(pool_.yaw[h])
            );
            const Vec2 delta_centers = shortest_delta_vec(
                {pool_.x[i], pool_.y[i]}, {pool_.x[h], pool_.y[h]}, world_w, world_h, topo
            );
            const float gap_x = delta_centers.x + h_off.x - p_off.x;
            const float gap_y = delta_centers.y + h_off.y - p_off.y;
            const float gap_d = std::sqrt(gap_x * gap_x + gap_y * gap_y);
            const float r_loc = segment_bounding_radius(pool_.blueprint[i].segments[lcell]);
            const float r_host = segment_bounding_radius(pool_.blueprint[h].segments[hcell]);
            const float max_tether = 4.5f * (r_loc + r_host) * 0.5f;

            if (gap_d > max_tether) {
                pool_.latch_type[i] = LatchType::None;
                pool_.latch_target[i] = kInvalidHandle;
                continue;
            }

            // Velocity matching + firm tether pull toward host contact point.
            const float target_gap = r_loc + r_host;
            if (gap_d > target_gap && gap_d > 1e-4f) {
                const float pull = (gap_d - target_gap) * 36.0f;
                pool_.force_x[i] += (gap_x / gap_d) * pull * pool_.mass[i];
                pool_.force_y[i] += (gap_y / gap_d) * pull * pool_.mass[i];
            }
            pool_.vx[i] = pool_.vx[i] * 0.25f + pool_.vx[h] * 0.75f;
            pool_.vy[i] = pool_.vy[i] * 0.25f + pool_.vy[h] * 0.75f;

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
            const Vec2 d_anc = shortest_delta_vec(
                {pool_.x[i], pool_.y[i]}, {pool_.latch_anchor_x[i], pool_.latch_anchor_y[i]},
                world_w, world_h, topo
            );
            const float anc_dist = d_anc.length();
            if (anc_dist > 3.5f * pool_.radius[i]) {
                pool_.latch_type[i] = LatchType::None;
                continue;
            }
            // Strong holding force & damping countering ambient currents.
            const float anchor_damp = std::exp(-config_.rock_anchor_drag * dt);
            pool_.vx[i] *= anchor_damp;
            pool_.vy[i] *= anchor_damp;
            pool_.omega_yaw[i] *= anchor_damp;
            pool_.force_x[i] = d_anc.x * 24.0f * pool_.mass[i];
            pool_.force_y[i] = d_anc.y * 24.0f * pool_.mass[i];
            pool_.torque_yaw[i] *= 0.1f;
        }
    }

    // ------------------------------------------------------------------------
    // Step 2D: Integration, rock/wall resolution, physiology, growth & spores.
    // ------------------------------------------------------------------------
    const float core_base_upkeep = cell_spec(CellType::Core).basal_upkeep;
    const int grid_w = static_cast<int>(fields_.width());
    const int grid_h = static_cast<int>(fields_.height());
    const float tile_w = fields_.cell_width();
    const float tile_h = fields_.cell_height();
    const float inv_tile_w = 1.0f / tile_w;
    const float inv_tile_h = 1.0f / tile_h;

    // Exact circle-vs-rock-tile-AABB overlap evaluator for multi-cell bodies (handles both
    // interior rock tiles and Bounded world walls in unwrapped coordinates without seam artifacts).
    auto eval_body_rock = [&](
        float px, float py, float cos_a, float sin_a,
        const BodyBlueprint& bp_ref, const BodyState& b_ref,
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

            if (fields_.is_rock_at(cx, cy) ||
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
                    if (!out_wall && !fields_.is_rock_cell(tx, ty)) {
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

        const float inv_m = pool_.inv_mass[i];
        const float inv_i = pool_.inv_inertia[i];
        const float lin_drag_factor = std::exp(-pool_.drag[i] * dt);

        float vx = (pool_.vx[i] + pool_.force_x[i] * inv_m * dt) * lin_drag_factor;
        float vy = (pool_.vy[i] + pool_.force_y[i] * inv_m * dt) * lin_drag_factor;
        float omega = (pool_.omega_yaw[i] + pool_.torque_yaw[i] * inv_i * dt) * ang_drag_factor;

        const float speed_sq = vx * vx + vy * vy;
        if (speed_sq > max_speed_sq && speed_sq > 0.0f) {
            const float s = max_speed / std::sqrt(speed_sq);
            vx *= s;
            vy *= s;
        }
        omega = std::clamp(omega, -max_omega, max_omega);

        const float old_x = pool_.x[i];
        const float old_y = pool_.y[i];
        const float old_angle = pool_.yaw[i];
        float nx = old_x + vx * dt;
        float ny = old_y + vy * dt;
        float new_angle = wrap_angle(old_angle + omega * dt);

        // Apply world topology for center.
        if (bounded) {
            const float r = std::min(pool_.radius[i], 0.45f * std::min(world_w, world_h));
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

        // Resolve center rock barrier collisions (slide along open axis or bounce back).
        if (fields_.is_rock_at(nx, ny)) {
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

        // Multi-cell exact circle-vs-rock-tile-AABB collision resolution.
        const BodyBlueprint& bp = pool_.blueprint[i];
        BodyState& b = pool_.body[i];
        float cos_na = std::cos(new_angle);
        float sin_na = std::sin(new_angle);

        if (b.grown_count > 1U) {
            // Fast bounding-box pre-check: skip per-cell AABB checks if no solid tile is near the body!
            const float br = b.bounding_radius;
            const int bgx0 = static_cast<int>(std::floor((nx - br) * inv_tile_w));
            const int bgx1 = static_cast<int>(std::floor((nx + br) * inv_tile_w));
            const int bgy0 = static_cast<int>(std::floor((ny - br) * inv_tile_h));
            const int bgy1 = static_cast<int>(std::floor((ny + br) * inv_tile_h));
            bool near_any_solid = bounded && (bgx0 < 0 || bgx1 >= grid_w || bgy0 < 0 || bgy1 >= grid_h);
            if (!near_any_solid) {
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
                    eval_body_rock(nx, ny, cos_na, sin_na, bp, b, push_x, push_y, center_hits, max_pen);
                    if (max_pen <= 1e-4f) {
                        break;
                    }
                    had_overlap = true;
                    pool_.touched_rock[i] = 1U;
                    const float plen_sq = push_x * push_x + push_y * push_y;
                    if (plen_sq > 1e-8f) {
                        const float cand_x = apply_topology_coord(nx + push_x, world_w, topo);
                        const float cand_y = apply_topology_coord(ny + push_y, world_h, topo);
                        if (!fields_.is_rock_at(cand_x, cand_y)) {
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

                // Re-check after pushout; if any peripheral cell center is still inside rock (e.g., from
                // fast rotation or entering a narrow corridor), block rotation and/or translation cleanly!
                if (had_overlap) {
                    eval_body_rock(nx, ny, cos_na, sin_na, bp, b, push_x, push_y, center_hits, max_pen);
                    if (center_hits > 0) {
                        pool_.touched_rock[i] = 1U;
                        const float cos_oa = std::cos(old_angle);
                        const float sin_oa = std::sin(old_angle);

                        float op_x = 0.0f, op_y = 0.0f, op_pen = 0.0f;
                        int old_hits = 0;
                        eval_body_rock(old_x, old_y, cos_oa, sin_oa, bp, b, op_x, op_y, old_hits, op_pen);

                        bool resolved = false;
                        // 1) Try blocking rotation only (keep translation).
                        if (std::abs(wrap_angle(new_angle - old_angle)) > 1e-5f) {
                            float tpx = 0.0f, tpy = 0.0f, tpen = 0.0f;
                            int thits = 0;
                            eval_body_rock(nx, ny, cos_oa, sin_oa, bp, b, tpx, tpy, thits, tpen);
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
                            eval_body_rock(old_x, old_y, cos_na, sin_na, bp, b, tpx, tpy, thits, tpen);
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

        // Final rock containment guarantee for center.
        if (fields_.is_rock_at(nx, ny)) {
            nx = old_x;
            ny = old_y;
            vx *= -0.3f;
            vy *= -0.3f;
        }

        // Post-resolution Grip rock-anchor detection (always records a clean non-penetrating anchor!).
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
                const float probe_r = std::max(2.0f, segment_bounding_radius(bp.segments[k])) * 2.2f;
                const Vec3 lm = b.poses[k].local_mid();
                const Vec2 off = local_to_world_offset(lm.x, lm.y, cos_na, sin_na);
                const float cx = nx + off.x;
                const float cy = ny + off.y;
                const Vec3 lf = b.poses[k].local_orient.forward();
                const float lxy = std::sqrt(lf.x * lf.x + lf.y * lf.y);
                const Vec2 ldir = (lxy > 1e-4f) ? Vec2{lf.x / lxy, lf.y / lxy} : Vec2{1.0f, 0.0f};
                const Vec2 gdir = local_to_world_offset(ldir.x, ldir.y, cos_na, sin_na);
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
                if (near_rock) {
                    pool_.latch_type[i] = LatchType::Rock;
                    pool_.latch_local_cell[i] = static_cast<uint8_t>(k);
                    pool_.latch_anchor_x[i] = nx;
                    pool_.latch_anchor_y[i] = ny;
                    break;
                }
            }
        }

        pool_.x[i] = nx;
        pool_.y[i] = ny;
        pool_.vx[i] = vx;
        pool_.vy[i] = vy;
        pool_.omega_yaw[i] = omega;
        pool_.yaw[i] = new_angle;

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
                    const float emit_amt = req * 0.25f;
                    const float cost = emit_amt * config_.pheromone_emit_cost;
                    if (!config_.enable_ecology || pool_.energy[i] > cost + 0.25f) {
                        const Vec3 lm = b.poses[k].local_mid();
                        const Vec2 off = local_to_world_offset(lm.x, lm.y, cos_na, sin_na);
                        fields_.emit_pheromone(ch, nx + off.x, ny + off.y, emit_amt);
                        if (config_.enable_ecology) {
                            pool_.energy[i] -= cost;
                        }
                    }
                }
            }
        }

        if (!config_.enable_ecology) {
            continue;
        }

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
            // Basal upkeep scaled by cell composition + dormancy + thermoregulation + coloration + muscles.
            const float upkeep_scale = b.total_upkeep / core_base_upkeep;
            float basal = config_.basal_energy_burn * upkeep_scale;
            if (dormant) {
                basal *= config_.dormancy_upkeep_scale;
            }
            const float excess_temp = std::max(0.0f, std::abs(pool_.sensed_temperature[i] - tr.temp_preference) - 8.0f);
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

            // Photosynthesizer solar energy generation (scaled by local sunlight; 20% trickle when dormant).
            if (b.type_counts[static_cast<uint8_t>(OrganType::Photosynthesizer)] > 0U) {
                const float dorm_scale = dormant ? 0.20f : 1.0f;
                for (uint32_t k = 0; k < bp.count; ++k) {
                    if (!b.is_segment_grown(k) || bp.segments[k].type != OrganType::Photosynthesizer) {
                        continue;
                    }
                    const Vec3 lm = b.poses[k].local_mid();
                    const Vec2 off = local_to_world_offset(lm.x, lm.y, cos_na, sin_na);
                    const float cell_sun = fields_.sample_sunlight(nx + off.x, ny + off.y);
                    pool_.energy[i] = std::min(
                        pool_.max_energy[i],
                        pool_.energy[i] + cell_sun * config_.photosynthesis_rate * dorm_scale * dt
                    );
                }
            }

            // Mouth grazing & scavenging (at Mouth world positions, tuned by diet trait).
            const float ingest_cmd = clamp_finite(act.ingest, 0.0f, 1.0f);
            if (!dormant && b.type_counts[static_cast<uint8_t>(OrganType::Mouth)] > 0U && ingest_cmd > 0.05f) {
                const float herb_eff = 1.0f - 0.75f * tr.diet;
                const float scav_eff = 0.25f + 0.75f * tr.diet;
                for (uint32_t k = 0; k < bp.count; ++k) {
                    if (!b.is_segment_grown(k) || bp.segments[k].type != OrganType::Mouth) {
                        continue;
                    }
                    if (pool_.energy[i] >= pool_.max_energy[i] && pool_.biomass[i] >= b.max_biomass) {
                        break;
                    }
                    const Vec3 lm = b.poses[k].local_mid();
                    const Vec2 off = local_to_world_offset(lm.x, lm.y, cos_na, sin_na);
                    const float mx = nx + off.x;
                    const float my = ny + off.y;

                    const float eaten_p = fields_.graze_plant(mx, my, config_.graze_rate * ingest_cmd * herb_eff * dt);
                    const float eaten_d = fields_.consume_detritus(mx, my, config_.graze_rate * ingest_cmd * scav_eff * dt);
                    const float total_eaten = eaten_p + eaten_d;
                    if (total_eaten > 0.0f) {
                        const float gained_e = eaten_p * config_.energy_per_plant * herb_eff +
                                               eaten_d * config_.energy_per_detritus * scav_eff;
                        pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + gained_e);
                        pool_.biomass[i] += total_eaten;
                    }
                }
            } else if (!dormant && b.grown_count == 1U &&
                       b.type_counts[static_cast<uint8_t>(OrganType::Mouth)] == 0U &&
                       b.type_counts[static_cast<uint8_t>(OrganType::Photosynthesizer)] == 0U) {
                // Newly germinated 1-segment zygote (or single-segment Core): minimal baseline grazing.
                if (pool_.energy[i] < pool_.max_energy[i] || pool_.biomass[i] < b.max_biomass) {
                    const float eaten = fields_.graze_plant(nx, ny, config_.graze_rate * dt);
                    if (eaten > 0.0f) {
                        pool_.energy[i] = std::min(pool_.max_energy[i], pool_.energy[i] + eaten * config_.energy_per_plant);
                        pool_.biomass[i] += eaten;
                    }
                }
            }

            // Strictly conservative excretion of excess biomass above body storage capacity.
            if (pool_.biomass[i] > b.max_biomass) {
                const float waste = pool_.biomass[i] - b.max_biomass;
                if (fields_.deposit_detritus(nx, ny, waste)) {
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
            if (!dormant && b.grown_count < bp.count &&
                pool_.energy[i] >= pool_.max_energy[i] * tr.growth_energy_ratio &&
                pool_.energy[i] > config_.cell_growth_energy_cost + 2.0f) {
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
                    const Vec2 cand_off = local_to_world_offset(m_loc.x, m_loc.y, cos_na, sin_na);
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
                            pool_.energy[i] -= config_.cell_growth_energy_cost;
                            b.grown_mask |= (1U << next_k);
                            b.segment_hp[next_k] = 0.5f * segment_max_hp(ng);

                            const Vec3 d_com = recompute_body_physics(b, bp, config_.linear_drag);
                            if (d_com.x * d_com.x + d_com.y * d_com.y > 1e-8f) {
                                const Vec2 shift = local_to_world_offset(d_com.x, d_com.y, cos_na, sin_na);
                                const float sx = apply_topology_coord(pool_.x[i] + shift.x, world_w, topo);
                                const float sy = apply_topology_coord(pool_.y[i] + shift.y, world_h, topo);
                                if (!fields_.is_rock_at(sx, sy)) {
                                    pool_.x[i] = sx;
                                    pool_.y[i] = sy;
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
                            pb.desc.yaw = wrap_angle(new_angle + asex_rng.uniform_f32(-0.6f, 0.6f));
                            pb.desc.vx = pool_.vx[i] + chosen_dir.x * 6.0f;
                            pb.desc.vy = pool_.vy[i] + chosen_dir.y * 6.0f;
                            pb.desc.omega_yaw = 0.0f;
                            pb.desc.species_id = pool_.species_id[i];
                            pb.desc.flags = kEntityFlagAlive;
                            pb.desc.use_blueprint = true;
                            pb.desc.blueprint = child_g.blueprint;
                            pb.desc.use_program = true;
                            pb.desc.program = child_g.program;
                            pb.desc.generation = pool_.generation[i] + 1U;
                            pb.desc.initial_grown_segments = 1U;
                            pb.desc.drag_scale = config_.linear_drag;
                            pb.desc.traits = child_g.traits;
                            pb.desc.use_traits_color = true;
                            pb.desc.parent_id = pool_.id[i];
                            pb.desc.energy = invested * 0.90f;
                            pb.desc.biomass = child_bio;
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
                    const Vec3 lm = b.poses[sac_k].local_mid();
                    const Vec3 lf = b.poses[sac_k].local_orient.forward();
                    const float lxy = std::sqrt(lf.x * lf.x + lf.y * lf.y);
                    const Vec2 ldir = (lxy > 1e-4f) ? Vec2{lf.x / lxy, lf.y / lxy} : Vec2{1.0f, 0.0f};
                    const Vec2 sac_off = local_to_world_offset(lm.x, lm.y, cos_na, sin_na);
                    const Vec2 wdir = local_to_world_offset(ldir.x, ldir.y, cos_na, sin_na);
                    const float sac_rad = segment_bounding_radius(bp.segments[sac_k]);
                    const float raw_sx = pool_.x[i] + sac_off.x + wdir.x * (sac_rad * 2.2f);
                    const float raw_sy = pool_.y[i] + sac_off.y + wdir.y * (sac_rad * 2.2f);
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

                                PendingBirth pb{};
                                pb.kind = BirthKind::Spore;
                                pb.parent_species_id = pool_.species_id[i];
                                pb.mutation_events = mut_cnt;
                                pb.desc.x = sx;
                                pb.desc.y = sy;
                                pb.desc.yaw = new_angle;
                                pb.desc.vx = pool_.vx[i] + wdir.x * config_.spore_launch_speed;
                                pb.desc.vy = pool_.vy[i] + wdir.y * config_.spore_launch_speed;
                                pb.desc.omega_yaw = 0.0f;
                                pb.desc.species_id = pool_.species_id[i];
                                pb.desc.flags = static_cast<uint8_t>(kEntityFlagAlive | kEntityFlagSpore);
                                pb.desc.use_blueprint = true;
                                pb.desc.blueprint = spore_g.blueprint;
                                pb.desc.use_program = true;
                                pb.desc.program = spore_g.program;
                                pb.desc.generation = pool_.generation[i] + 1U;
                                pb.desc.initial_grown_segments = 1U;
                                pb.desc.drag_scale = config_.linear_drag;
                                pb.desc.traits = spore_g.traits;
                                pb.desc.use_traits_color = true;
                                pb.desc.parent_id = pool_.id[i];
                                pb.desc.energy = config_.spore_launch_energy * 0.85f;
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

        // Death check: Core destroyed or starved.
        if (pool_.energy[i] <= 0.0f || b.segment_hp[0] <= 0.0f || pool_.hp[i] <= 0.0f) {
            pool_.flags[i] = static_cast<uint8_t>(pool_.flags[i] | kEntityFlagPendingDeath);
        }
    }

    // ------------------------------------------------------------------------
    // Step 2E: Sweep dead entities in deterministic reverse dense order.
    // ------------------------------------------------------------------------
    for (uint32_t rev = count; rev > 0U; --rev) {
        const uint32_t i = rev - 1U;
        if ((pool_.flags[i] & kEntityFlagPendingDeath) != 0U) {
            if (pool_.biomass[i] > 0.0f) {
                (void)fields_.deposit_detritus(pool_.x[i], pool_.y[i], pool_.biomass[i]);
            }
            phylogeny_.on_entity_died(pool_.species_id[i], tick_);
            pool_.despawn_dense(i);
            ++total_deaths_;
        }
    }

    // ------------------------------------------------------------------------
    // Step 2F: Commit queued births (spores, asexual buds, sexual offspring)
    // in deterministic canonical order with genetic-distance speciation.
    // ------------------------------------------------------------------------
    for (PendingBirth& pb : pending_births_) {
        pb.desc.x = apply_topology_coord(pb.desc.x, world_w, topo);
        pb.desc.y = apply_topology_coord(pb.desc.y, world_h, topo);
        const EntityHandle sh = pool_.spawn(pb.desc);
        if (sh.is_valid()) {
            ++total_spawns_;
            total_mutations_ += pb.mutation_events;
            const uint32_t idx = pool_.resolve_dense(sh);
            if (idx != EntityHandle::kInvalidSlot) {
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
            }
        } else if (pb.desc.biomass > 0.0f) {
            // Defensive fallback: return offspring biomass to detritus if pool unexpectedly full.
            (void)fields_.deposit_detritus(pb.desc.x, pb.desc.y, pb.desc.biomass);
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

        // Sample candidate grid cells to pick a sunlit, nutrient-rich passable zone.
        uint32_t best_cell = cell_cnt;
        float best_score = -1.0f;
        for (int attempt = 0; attempt < 32; ++attempt) {
            const uint32_t idx = abio_rng.range_u32(cell_cnt);
            if (rocks[idx] != 0U || nutr_arr[idx] < seed_bio) {
                continue;
            }
            const float score = (0.15f + sun_arr[idx]) * nutr_arr[idx];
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

        // Strictly conserve matter: draw seed biomass directly from local dissolved nutrient.
        const float drawn_bio = fields_.consume_nutrient(px, py, seed_bio);
        if (drawn_bio <= 1e-6f) {
            continue;
        }

        PhysiologyTraits tr{};
        tr.diet = make_auto ? 0.0f : 0.12f;
        tr.toxin_resistance = abio_rng.uniform_f32(0.05f, 0.25f);
        tr.temp_preference = fields_.sample_temperature(px, py);
        tr.base_r = make_auto ? 0.20f : 0.35f;
        tr.base_g = make_auto ? 0.82f : 0.78f;
        tr.base_b = make_auto ? 0.32f : 0.62f;
        tr.repro_energy_ratio = 0.76f;
        tr.offspring_energy_share = 0.42f;
        tr.mating_preference = 0.50f;
        tr.mutation_rate = abio_rng.uniform_f32(0.06f, 0.14f);

        GpProgram prog = make_primordial_seed_program();
        Genome g{bp, tr, prog};
        sanitize_genome(g);

        EntitySpawnDesc desc{};
        desc.x = px;
        desc.y = py;
        desc.z = fields_.sample_height(px, py);
        desc.yaw = abio_rng.uniform_f32(-kPi, kPi);
        desc.species_id = 0U; // Register fresh founder clade.
        desc.flags = kEntityFlagAlive;
        desc.use_blueprint = true;
        desc.blueprint = g.blueprint;
        desc.use_program = true;
        desc.program = g.program;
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
    for (uint32_t i = 0; i < pool_.count(); ++i) {
        entity_bio += static_cast<double>(pool_.biomass[i]);
        energy_sum += static_cast<double>(pool_.energy[i]);
        genome_len_sum += static_cast<double>(pool_.brain[i].length);
        const PhysiologyTraits& tr = pool_.traits[i];
        mut_rate_sum += static_cast<double>(tr.mutation_rate);
        diet_sum += static_cast<double>(tr.diet);
        tox_res_sum += static_cast<double>(tr.toxin_resistance);
        temp_pref_sum += static_cast<double>(tr.temp_preference);
        mating_pref_sum += static_cast<double>(tr.mating_preference);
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

    stats.entity_biomass = entity_bio;
    stats.total_matter = matter.total() + entity_bio;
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
    }
    stats.global_sunlight = fields_.cycle_state().global_sunlight;
    stats.global_temp_offset = fields_.cycle_state().global_temp_offset;
    stats.day_phase = fields_.cycle_state().day_phase;
    stats.season_phase = fields_.cycle_state().season_phase;
    return stats;
}

uint32_t Simulation::find_dense_by_id(uint64_t entity_id) const noexcept {
    if (entity_id == 0ULL) {
        return EntityHandle::kInvalidSlot;
    }
    const uint32_t n = pool_.count();
    for (uint32_t i = 0; i < n; ++i) {
        if (pool_.id[i] == entity_id) {
            return i;
        }
    }
    return EntityHandle::kInvalidSlot;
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
    fields_.sync_live_config(config_, tick_);
}

uint32_t Simulation::apply_rock_brush(float wx, float wy, float radius, bool add_rock) {
    const float delta_h = add_rock
        ? (2.0f * config_.terrain_height_scale)
        : (-2.0f * config_.terrain_height_scale);
    const uint32_t modified = fields_.apply_terrain_sculpt_brush(wx, wy, radius, delta_h);
    if (modified == 0U) {
        return 0U;
    }

    const uint32_t gw = fields_.width();
    const uint32_t gh = fields_.height();
    const float cw = fields_.cell_width();
    const float ch = fields_.cell_height();
    const int max_ring = static_cast<int>(std::max(gw, gh));
    const auto& rocks = fields_.rock_mask();
    bool any_moved = false;

    const uint32_t n = pool_.count();
    for (uint32_t i = 0; i < n; ++i) {
        if (add_rock) {
            bool overlapping = fields_.is_rock_at(pool_.x[i], pool_.y[i]);
            if (!overlapping && pool_.body[i].grown_count > 1U) {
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
                int gx = 0;
                int gy = 0;
                fields_.world_to_grid(pool_.x[i], pool_.y[i], gx, gy);
                bool found = false;
                for (int r = 1; r <= max_ring && !found; ++r) {
                    for (int dy = -r; dy <= r && !found; ++dy) {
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
                                pool_.x[i] = (static_cast<float>(fx) + 0.5f) * cw;
                                pool_.y[i] = (static_cast<float>(fy) + 0.5f) * ch;
                                pool_.vx[i] = 0.0f;
                                pool_.vy[i] = 0.0f;
                                pool_.omega_yaw[i] = 0.0f;
                                pool_.latch_type[i] = LatchType::None;
                                pool_.latch_target[i] = kInvalidHandle;
                                any_moved = true;
                                found = true;
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            if (pool_.latch_type[i] == LatchType::Rock) {
                const float ax = pool_.latch_anchor_x[i];
                const float ay = pool_.latch_anchor_y[i];
                int gx = 0;
                int gy = 0;
                fields_.world_to_grid(ax, ay, gx, gy);
                bool near_rock = false;
                for (int dy = -1; dy <= 1 && !near_rock; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (fields_.is_rock_cell(gx + dx, gy + dy)) {
                            near_rock = true;
                            break;
                        }
                    }
                }
                if (!near_rock) {
                    pool_.latch_type[i] = LatchType::None;
                    pool_.latch_target[i] = kInvalidHandle;
                }
            }
        }
    }

    if (any_moved) {
        spatial_hash_.rebuild(pool_.x.data(), pool_.y.data(), pool_.radius.data(), pool_.count());
    }
    return modified;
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
    pool_.blueprint[i] = g.blueprint;
    pool_.traits[i] = g.traits;
    pool_.brain[i] = g.program;
    pool_.color_r[i] = g.traits.base_r;
    pool_.color_g[i] = g.traits.base_g;
    pool_.color_b[i] = g.traits.base_b;
    // Re-sync grown body to new blueprint count without losing grown progress.
    const uint32_t keep_grown = std::clamp<uint32_t>(pool_.body[i].grown_count, 1U, g.blueprint.count);
    init_body_state(pool_.body[i], g.blueprint, keep_grown, config_.linear_drag);
    pool_.latch_type[i] = LatchType::None;
    pool_.latch_target[i] = kInvalidHandle;
    pool_.sync_body_scalars(i);
    pool_.energy[i] = std::min(pool_.energy[i], pool_.max_energy[i]);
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
            pool_.blueprint[i] = g.blueprint;
            pool_.traits[i] = g.traits;
            pool_.brain[i] = g.program;
            pool_.color_r[i] = g.traits.base_r;
            pool_.color_g[i] = g.traits.base_g;
            pool_.color_b[i] = g.traits.base_b;
            const uint32_t keep_grown = std::clamp<uint32_t>(pool_.body[i].grown_count, 1U, g.blueprint.count);
            init_body_state(pool_.body[i], g.blueprint, keep_grown, config_.linear_drag);
            pool_.latch_type[i] = LatchType::None;
            pool_.latch_target[i] = kInvalidHandle;
            pool_.sync_body_scalars(i);
            pool_.energy[i] = std::min(pool_.energy[i], pool_.max_energy[i]);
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
    desc.z = fields_.sample_height(px, py);
    desc.yaw = rng.uniform_f32(-kPi, kPi);
    desc.species_id = arch + 1U;
    desc.flags = kEntityFlagAlive;
    desc.use_blueprint = true;
    desc.blueprint = g.blueprint;
    desc.use_program = true;
    desc.program = g.program;
    desc.generation = 0U;
    desc.initial_grown_segments = 0U; // Fully grown for immediate sandbox fun
    desc.drag_scale = config_.linear_drag;
    desc.traits = g.traits;
    desc.use_traits_color = true;
    desc.initial_energy_ratio = 0.70f;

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
    desc.z = fields_.sample_height(px, py);
    desc.yaw = 0.0f;
    desc.species_id = preferred_species_id;
    desc.flags = kEntityFlagAlive;
    desc.use_blueprint = true;
    desc.blueprint = g.blueprint;
    desc.use_program = true;
    desc.program = g.program;
    desc.generation = generation;
    desc.initial_grown_segments = 0U;
    desc.drag_scale = config_.linear_drag;
    desc.traits = g.traits;
    desc.use_traits_color = true;
    desc.initial_energy_ratio = 0.72f;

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
        for (float m : pool_.brain_mem[i]) {
            hasher.mix_f32(m);
        }
    }

    phylogeny_.hash_state(hasher);
    fields_.hash_state(hasher);
    return hasher.finish();
}

} // namespace cc
