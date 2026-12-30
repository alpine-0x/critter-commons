#include "test_framework.hpp"

#include "cc/genetics.hpp"
#include "cc/micro_fauna.hpp"
#include "cc/morphology.hpp"
#include "cc/persistence.hpp"
#include "cc/simulation.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace {

cc::WorldConfig make_flat_land_cfg(uint32_t threads = 1) {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Bounded;
    cfg.map_preset = cc::MapPreset::CanyonOasis;
    cfg.sea_level = 0.05f;
    cfg.terrain_height_scale = 80.0f;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 2.0f;
    cfg.current_strength = 0.0f;
    cfg.flow_drag = 0.0f;
    cfg.initial_entities = 0;
    cfg.initial_micro_fauna = 0;
    cfg.enable_micro_fauna = false;
    cfg.enable_ecology = false;
    cfg.enable_social = false;
    cfg.max_entities = 64;
    cfg.num_threads = threads;
    cfg.seed = 4242;
    cfg.dt = 1.0f / 60.0f;
    return cfg;
}

void test_wing_organ_and_shape_metrics() {
    CC_CHECK_EQ(cc::kOrganTypeCount, 18U);
    CC_CHECK_EQ(cc::kArchetypeCount, 14U);

    const auto& wing_spec = cc::organ_spec(cc::OrganType::Wing);
    const auto& core_spec = cc::organ_spec(cc::OrganType::Core);
    const auto& armor_spec = cc::organ_spec(cc::OrganType::Armor);
    CC_CHECK(std::string(wing_spec.name) == "Wing");
    CC_CHECK(wing_spec.mass < core_spec.mass * 0.55f);
    CC_CHECK(wing_spec.max_hp < core_spec.max_hp);
    CC_CHECK(wing_spec.mass < armor_spec.mass * 0.25f);

    cc::SegmentGene wing{};
    wing.type = cc::OrganType::Wing;
    wing.length = 7.0f;
    wing.radius_x = 2.4f;
    wing.radius_y = 0.35f;

    cc::SegmentGene proto_muscle{};
    proto_muscle.type = cc::OrganType::Muscle;
    proto_muscle.length = 7.0f;
    proto_muscle.radius_x = 2.4f;
    proto_muscle.radius_y = 0.35f;

    cc::SegmentGene round_leg{};
    round_leg.type = cc::OrganType::Muscle;
    round_leg.length = 5.0f;
    round_leg.radius_x = 0.9f;
    round_leg.radius_y = 0.9f;

    CC_CHECK(cc::segment_is_wing_like(wing));
    CC_CHECK(cc::segment_is_wing_like(proto_muscle));
    CC_CHECK(!cc::segment_is_wing_like(round_leg));
    CC_CHECK(cc::segment_wing_area(wing) > cc::segment_wing_area(proto_muscle) * 3.0f);
    CC_CHECK(cc::segment_wing_area(proto_muscle) > 10.0f);
    CC_CHECK_NEAR(cc::segment_wing_area(round_leg), 0.0f, 1e-6f);

    const auto glider_bp = cc::make_sky_glider_blueprint();
    cc::BodyState glider_body{};
    cc::init_body_state(glider_body, glider_bp);
    CC_CHECK(glider_body.total_wing_area > 200.0f);
    CC_CHECK(glider_body.type_counts[static_cast<uint8_t>(cc::OrganType::Wing)] >= 4U);

    const auto quad_bp = cc::make_quadruped_grazer_blueprint();
    cc::BodyState quad_body{};
    cc::init_body_state(quad_body, quad_bp);
    CC_CHECK_NEAR(quad_body.total_wing_area, 0.0f, 1e-5f);
}

void test_emergent_wing_loading_flight() {
    auto cfg = make_flat_land_cfg(1);
    cc::Simulation sim(cfg);

    // 1. Light SkyGlider starts on the ground and flaps upward with pitch_jump > 0.
    const float sx = 256.0f;
    const float sy = 256.0f;
    const float ground_z = sim.fields().sample_height(sx, sy);

    cc::EntitySpawnDesc light_desc{};
    light_desc.x = sx;
    light_desc.y = sy;
    light_desc.z = ground_z + 2.0f;
    light_desc.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
    light_desc.use_blueprint = true;
    light_desc.blueprint = cc::make_sky_glider_blueprint();
    light_desc.traits = cc::make_sky_glider_traits();
    light_desc.initial_energy_ratio = 0.9f;
    const auto h_light = sim.spawn_entity(light_desc);
    CC_CHECK(h_light.is_valid());

    // 2. Heavy armored twin: identical wings loaded down with 4 massive Armor plates.
    cc::BodyBlueprint heavy_bp = cc::make_sky_glider_blueprint();
    heavy_bp.bilateral_symmetry = false;
    for (int p = 0; p < 4 && heavy_bp.count < cc::kMaxBodySegments; ++p) {
        cc::SegmentGene arm{};
        arm.parent_idx = 0;
        arm.type = cc::OrganType::Armor;
        arm.attach_u = 0.25f + 0.15f * static_cast<float>(p);
        arm.attach_yaw = (p & 1) ? 0.4f : -0.4f;
        arm.attach_pitch = 0.2f;
        arm.length = 8.0f;
        arm.radius_x = 3.2f;
        arm.radius_y = 2.8f;
        heavy_bp.segments[heavy_bp.count++] = arm;
    }
    heavy_bp = cc::sanitize_blueprint(heavy_bp);

    cc::EntitySpawnDesc heavy_desc = light_desc;
    heavy_desc.x = sx + 80.0f;
    heavy_desc.y = sy;
    heavy_desc.z = sim.fields().sample_height(heavy_desc.x, heavy_desc.y) + 2.0f;
    heavy_desc.blueprint = heavy_bp;
    const auto h_heavy = sim.spawn_entity(heavy_desc);
    CC_CHECK(h_heavy.is_valid());

    const uint32_t il = sim.entities().resolve_dense(h_light);
    const uint32_t ih = sim.entities().resolve_dense(h_heavy);
    CC_CHECK(sim.entities().mass[ih] > sim.entities().mass[il] * 5.0f);

    sim.entities_mut().actuators[il].gait_drive = 1.0f;
    sim.entities_mut().actuators[il].pitch_jump = 0.85f;
    sim.entities_mut().actuators[ih].gait_drive = 1.0f;
    sim.entities_mut().actuators[ih].pitch_jump = 0.85f;

    float max_light_alt = 0.0f;
    float max_heavy_alt = 0.0f;
    for (int t = 0; t < 180; ++t) {
        sim.step();
        const uint32_t dl = sim.entities().resolve_dense(h_light);
        const uint32_t dh = sim.entities().resolve_dense(h_heavy);
        const float alt_l = sim.entities().z[dl] - sim.fields().sample_height(sim.entities().x[dl], sim.entities().y[dl]);
        const float alt_h = sim.entities().z[dh] - sim.fields().sample_height(sim.entities().x[dh], sim.entities().y[dh]);
        max_light_alt = std::max(max_light_alt, alt_l);
        max_heavy_alt = std::max(max_heavy_alt, alt_h);
    }

    const uint32_t dl_end = sim.entities().resolve_dense(h_light);
    const float end_light_alt = sim.entities().z[dl_end] - sim.fields().sample_height(sim.entities().x[dl_end], sim.entities().y[dl_end]);
    CC_CHECK(max_light_alt > 18.0f);
    CC_CHECK(end_light_alt > 12.0f);
    CC_CHECK(max_heavy_alt < 8.0f);
}

void test_gliding_and_updraft_soaring() {
    // Compare passive glide descent (gait_drive = 0) of:
    //   (a) Wingless Core vs (b) SkyGlider with zero updraft vs (c) SkyGlider with strong thermal updraft.
    auto run_drop = [](bool with_wings, float updraft_scale) -> float {
        auto cfg = make_flat_land_cfg(1);
        cfg.aero_updraft_scale = updraft_scale;
        cfg.base_temperature = 36.0f; // Warm sunlit desert/oasis -> strong positive thermal updraft
        cfg.day_length_ticks = 1800;
        cc::Simulation sim(cfg);
        // Advance simulation ticks to noon (~day_phase = 0.25) so full daytime sunlight drives thermals.
        sim.step_n(400);

        const float sx = 200.0f;
        const float sy = 256.0f;
        const float terr_z = sim.fields().sample_height(sx, sy);
        const float start_z = terr_z + 75.0f;

        cc::EntitySpawnDesc d{};
        d.x = sx;
        d.y = sy;
        d.z = start_z;
        d.vx = 28.0f;
        d.vy = 0.0f;
        d.vz = 0.0f;
        d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        d.use_blueprint = true;
        if (with_wings) {
            d.blueprint = cc::make_sky_glider_blueprint();
            d.traits = cc::make_sky_glider_traits();
        } else {
            cc::BodyBlueprint bare{};
            bare.count = 1;
            bare.segments[0] = cc::make_sky_glider_blueprint().segments[0];
            d.blueprint = cc::sanitize_blueprint(bare);
            d.traits = cc::make_sky_glider_traits();
        }
        d.initial_energy_ratio = 0.9f;
        const auto h = sim.spawn_entity(d);
        const uint32_t idx = sim.entities().resolve_dense(h);
        sim.entities_mut().actuators[idx].gait_drive = 0.0f;
        sim.entities_mut().actuators[idx].pitch_jump = 0.15f;

        sim.step_n(90);
        const uint32_t i_end = sim.entities().resolve_dense(h);
        return sim.entities().z[i_end] - sim.fields().sample_height(sim.entities().x[i_end], sim.entities().y[i_end]);
    };

    const float alt_bare = run_drop(false, 0.0f);
    const float alt_glide = run_drop(true, 0.0f);
    const float alt_thermal = run_drop(true, 1.8f);

    CC_CHECK(alt_glide > alt_bare + 20.0f);
    CC_CHECK(alt_thermal > alt_glide + 6.0f);
}

void test_severed_wing_asymmetric_roll() {
    auto cfg = make_flat_land_cfg(1);
    cc::Simulation sim(cfg);

    const float sx = 256.0f;
    const float sy = 256.0f;
    const float start_z = sim.fields().sample_height(sx, sy) + 55.0f;

    cc::EntitySpawnDesc d{};
    d.x = sx;
    d.y = sy;
    d.z = start_z;
    d.vx = 18.0f;
    d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
    d.use_blueprint = true;
    d.blueprint = cc::make_sky_glider_blueprint();
    d.traits = cc::make_sky_glider_traits();
    d.initial_energy_ratio = 0.9f;

    const auto h = sim.spawn_entity(d);
    const uint32_t idx = sim.entities().resolve_dense(h);
    sim.entities_mut().actuators[idx].gait_drive = 1.0f;
    sim.entities_mut().actuators[idx].pitch_jump = 0.5f;

    // Sever all right-side wing segments (side == -1) and prune disconnected tips!
    auto& body = sim.entities_mut().body[idx];
    const auto& bp = sim.entities().blueprint[idx];
    uint32_t severed = 0U;
    for (uint32_t k = 1; k < bp.count; ++k) {
        if (bp.segments[k].type == cc::OrganType::Wing && body.segment_side[k] < 0) {
            body.grown_mask &= ~(1U << k);
            body.segment_hp[k] = 0.0f;
            ++severed;
        }
    }
    CC_CHECK(severed >= 1U);
    float detached_bio = 0.0f;
    (void)cc::prune_disconnected_segments(body, bp, detached_bio);
    (void)cc::recompute_body_physics(body, bp, cfg.linear_drag);
    sim.entities_mut().sync_body_scalars(idx);

    float max_abs_roll = 0.0f;
    float max_abs_roll_torque = 0.0f;
    for (int t = 0; t < 45; ++t) {
        sim.step();
        const uint32_t i = sim.entities().resolve_dense(h);
        max_abs_roll = std::max(max_abs_roll, std::abs(sim.entities().roll[i]));
        max_abs_roll_torque = std::max(max_abs_roll_torque, std::abs(sim.entities().torque_roll[i]));
    }

    CC_CHECK(max_abs_roll_torque > 25.0f);
    CC_CHECK(max_abs_roll > 0.12f);
}

void test_rock_overflight_3d() {
    auto cfg = make_flat_land_cfg(1);
    cfg.gravity = 0.0f; // Pure kinematic rock barrier check at controlled altitudes
    cfg.terrain_height_scale = 24.0f;
    cfg.rock_threshold = 0.85f;
    cc::Simulation sim(cfg);

    // Paint a vertical wall of rock tiles across x in [240, 288] using terrain sculpt.
    CC_CHECK(sim.apply_rock_brush(264.0f, 256.0f, 36.0f, true) > 0U);
    CC_CHECK(sim.fields().is_rock_at(264.0f, 256.0f));
    const float rock_terr_z = sim.fields().sample_height(264.0f, 256.0f);

    // 1. Grounded creature pushed toward rock wall must be blocked!
    cc::EntitySpawnDesc ground_d{};
    ground_d.x = 200.0f;
    ground_d.y = 256.0f;
    ground_d.z = sim.fields().sample_height(200.0f, 256.0f) + 2.0f;
    ground_d.vx = 55.0f;
    ground_d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
    ground_d.use_blueprint = true;
    ground_d.blueprint = cc::make_quadruped_grazer_blueprint();
    const auto h_ground = sim.spawn_entity(ground_d);

    // 2. High-altitude flyer above rock_terr_z + 25 must fly cleanly OVER the rock wall!
    cc::EntitySpawnDesc air_d{};
    air_d.x = 200.0f;
    air_d.y = 256.0f;
    air_d.z = rock_terr_z + 28.0f;
    air_d.vx = 55.0f;
    air_d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
    air_d.use_blueprint = true;
    air_d.blueprint = cc::make_sky_glider_blueprint();
    const auto h_air = sim.spawn_entity(air_d);

    for (int t = 0; t < 120; ++t) {
        const uint32_t ig = sim.entities().resolve_dense(h_ground);
        const uint32_t ia = sim.entities().resolve_dense(h_air);
        sim.entities_mut().vx[ig] = 55.0f;
        sim.entities_mut().vy[ig] = 0.0f;
        sim.entities_mut().vx[ia] = 55.0f;
        sim.entities_mut().vy[ia] = 0.0f;
        sim.entities_mut().vz[ia] = 0.0f;
        sim.step();
    }

    const uint32_t ig_end = sim.entities().resolve_dense(h_ground);
    const uint32_t ia_end = sim.entities().resolve_dense(h_air);
    CC_CHECK(sim.entities().x[ig_end] < 252.0f); // Blocked by rock wall
    CC_CHECK(sim.entities().x[ia_end] > 305.0f); // Flew cleanly over rock wall!
}

void test_all_14_archetypes_valid_and_viable() {
    CC_CHECK_EQ(cc::kArchetypeCount, 14U);

    cc::WorldConfig cfg{};
    cfg.world_width = 1024.0f;
    cfg.world_height = 1024.0f;
    cfg.grid_width = 64;
    cfg.grid_height = 64;
    cfg.initial_entities = 0;
    cfg.initial_micro_fauna = 200;
    cfg.enable_micro_fauna = true;
    cfg.max_entities = 128;
    cfg.num_threads = 2;
    cfg.seed = 2026;
    cc::Simulation sim(cfg);

    for (uint32_t a = 0; a < cc::kArchetypeCount; ++a) {
        const auto bp = cc::make_archetype_blueprint(a);
        const auto tr = cc::make_archetype_traits(a);
        const auto brain = cc::make_archetype_brain(a);
        const char* name = cc::archetype_name(static_cast<cc::ArchetypeKind>(a));

        CC_CHECK(name != nullptr && std::string(name).size() > 0U);
        CC_CHECK(bp.count >= 5U && bp.count <= cc::kMaxBodySegments);
        CC_CHECK(brain.synapse_count >= 10U && brain.synapse_count <= cc::kMaxBrainSynapses);

        // Verify bilateral symmetry involution on every archetype
        const auto sides = cc::compute_segment_sides(bp);
        for (uint32_t k = 1; k < bp.count; ++k) {
            if (bp.bilateral_symmetry && sides[k] != 0) {
                const int8_t m = cc::find_mirror_segment(bp, k);
                CC_CHECK(m >= 1 && static_cast<uint32_t>(m) < bp.count);
                CC_CHECK_EQ(cc::find_mirror_segment(bp, static_cast<uint32_t>(m)), static_cast<int8_t>(k));
            }
        }

        // Verify traits sanitize idempotently
        const auto tr2 = cc::sanitize_traits(tr);
        CC_CHECK_NEAR(tr.diet, tr2.diet, 1e-6f);
        CC_CHECK_NEAR(tr.aquatic_terrestrial, tr2.aquatic_terrestrial, 1e-6f);

        // Spawn in a passable spot and step
        float sx = 128.0f + static_cast<float>((a % 5U) * 160U);
        float sy = 160.0f + static_cast<float>((a / 5U) * 240U);
        if (sim.fields().is_rock_at(sx, sy)) {
            for (int r = 1; r <= 20 && sim.fields().is_rock_at(sx, sy); ++r) {
                for (int dy = -r; dy <= r && sim.fields().is_rock_at(sx, sy); ++dy) {
                    for (int dx = -r; dx <= r; ++dx) {
                        const float cx = std::clamp(sx + static_cast<float>(dx) * 16.0f, 32.0f, cfg.world_width - 32.0f);
                        const float cy = std::clamp(sy + static_cast<float>(dy) * 16.0f, 32.0f, cfg.world_height - 32.0f);
                        if (!sim.fields().is_rock_at(cx, cy)) {
                            sx = cx;
                            sy = cy;
                            break;
                        }
                    }
                }
            }
        }
        const auto h = sim.spawn_archetype_at(a, sx, sy, a + 1U);
        CC_CHECK(h.is_valid());
    }

    CC_CHECK_EQ(sim.entities().count(), cc::kArchetypeCount);
    sim.step_n(60);
    CC_CHECK(sim.entities().count() >= cc::kArchetypeCount);
    for (uint32_t i = 0; i < sim.entities().count(); ++i) {
        CC_CHECK(std::isfinite(sim.entities().x[i]));
        CC_CHECK(std::isfinite(sim.entities().y[i]));
        CC_CHECK(std::isfinite(sim.entities().z[i]));
        CC_CHECK(std::isfinite(sim.entities().energy[i]));
    }
}

void test_micro_fauna_ecology_and_matter_conservation() {
    cc::WorldConfig cfg{};
    cfg.world_width = 768.0f;
    cfg.world_height = 768.0f;
    cfg.grid_width = 48;
    cfg.grid_height = 48;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Bounded;
    cfg.map_preset = cc::MapPreset::Archipelago;
    cfg.start_origin = cc::StartOrigin::MultiHabitat;
    cfg.initial_entities = 60;
    cfg.max_entities = 256;
    cfg.enable_micro_fauna = true;
    cfg.max_micro_fauna = 1024;
    cfg.initial_micro_fauna = 360;
    cfg.enable_ecology = true;
    cfg.enable_reproduction = true;
    cfg.abiogenesis_floor = 0;
    cfg.num_threads = 2;
    cfg.seed = 7771;
    cfg.dt = 1.0f / 30.0f;

    cc::Simulation sim(cfg);
    const auto s0 = sim.compute_stats();
    CC_CHECK(s0.micro_fauna_count > 100U);
    CC_CHECK(s0.micro_insects > 0U);
    CC_CHECK(s0.micro_beetles > 0U);
    CC_CHECK(s0.micro_plankton > 0U);
    CC_CHECK(s0.micro_fauna_biomass > 1.0);
    CC_CHECK(s0.habitat_aerial > 0U);

    // Step 300 ticks and verify strict closed-system matter conservation (including micro-fauna biomass)!
    const double initial_matter = s0.total_matter;
    for (int block = 0; block < 6; ++block) {
        sim.step_n(50);
        const auto st = sim.compute_stats();
        const double rel_err = std::abs(st.total_matter - initial_matter) / std::max(initial_matter, 1.0);
        CC_CHECK(rel_err < 1e-4);
    }

    // Verify all surviving micro-fauna stay in finite valid world bounds & habitats.
    const auto& mp = sim.micro_fauna();
    const float sea_z = sim.fields().sea_level_z();
    for (uint32_t i = 0; i < mp.count(); ++i) {
        CC_CHECK(std::isfinite(mp.x[i]) && mp.x[i] >= 0.0f && mp.x[i] <= cfg.world_width);
        CC_CHECK(std::isfinite(mp.y[i]) && mp.y[i] >= 0.0f && mp.y[i] <= cfg.world_height);
        CC_CHECK(std::isfinite(mp.z[i]));
        CC_CHECK(mp.biomass[i] >= 0.0f);
        if (mp.guild[i] == static_cast<uint8_t>(cc::MicroGuild::Zooplankton)) {
            CC_CHECK(mp.z[i] <= sea_z + 0.1f);
        }
    }

    // Verify direct predation & fission conservation on a targeted pair.
    {
        auto pcfg = make_flat_land_cfg(1);
        pcfg.enable_micro_fauna = true;
        pcfg.max_micro_fauna = 64;
        pcfg.initial_micro_fauna = 0;
        pcfg.enable_ecology = true;
        cc::Simulation psim(pcfg);
        const float px = 256.0f, py = 256.0f;
        const float tz = psim.fields().sample_height(px, py);

        // Spawn 1 well-fed micro insect right in front of a hungry SkyGlider + 1 ready-to-split beetle elsewhere
        CC_CHECK(psim.micro_fauna_mut().spawn(cc::MicroGuild::FlyingInsect, px + 1.0f, py, tz + 22.0f, 0.0f, 0.06f, 1.0f, 0.0f));
        CC_CHECK(psim.micro_fauna_mut().spawn(cc::MicroGuild::GroundBeetle, px + 100.0f, py, tz + 0.6f, 0.0f, 0.095f, 1.1f, 0.0f));

        cc::EntitySpawnDesc pred{};
        pred.x = px;
        pred.y = py;
        pred.z = tz + 22.0f;
        pred.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        pred.use_blueprint = true;
        pred.blueprint = cc::make_sky_glider_blueprint();
        pred.traits = cc::make_sky_glider_traits();
        pred.initial_energy_ratio = 0.40f;
        const auto hp = psim.spawn_entity(pred);
        const uint32_t ip = psim.entities().resolve_dense(hp);
        psim.entities_mut().actuators[ip].ingest = 1.0f;

        const double m_before = psim.compute_stats().total_matter;
        const float bio_before = psim.entities().biomass[ip];
        const float e_before = psim.entities().energy[ip];

        psim.step();

        const double m_after = psim.compute_stats().total_matter;
        CC_CHECK(std::abs(m_after - m_before) / std::max(m_before, 1.0) < 1e-6);
        CC_CHECK(psim.entities().biomass[ip] > bio_before + 0.02f); // Assimilated 45% of 0.06 = 0.027
        CC_CHECK(psim.entities().energy[ip] > e_before + 0.5f);     // Gained ATP energy from eating insect
        // Insect was eaten (-1) and ready-to-split beetle split (+1) => 2 beetles remain!
        CC_CHECK_EQ(psim.compute_stats().micro_insects, 0U);
        CC_CHECK_EQ(psim.compute_stats().micro_beetles, 2U);
    }
}

void test_micro_fauna_and_flight_determinism_and_persistence() {
    auto make_cfg = [](uint32_t threads) {
        cc::WorldConfig cfg{};
        cfg.world_width = 768.0f;
        cfg.world_height = 768.0f;
        cfg.grid_width = 48;
        cfg.grid_height = 48;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = cc::MapPreset::Archipelago;
        cfg.start_origin = cc::StartOrigin::MultiHabitat;
        cfg.initial_entities = 90;
        cfg.max_entities = 256;
        cfg.enable_micro_fauna = true;
        cfg.max_micro_fauna = 1024;
        cfg.initial_micro_fauna = 400;
        cfg.num_threads = threads;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.seed = 90901ULL;
        cfg.dt = 1.0f / 60.0f;
        return cfg;
    };

    cc::Simulation sim1(make_cfg(1));
    cc::Simulation sim4(make_cfg(4));

    sim1.step_n(80);
    sim4.step_n(80);
    CC_CHECK_EQ(sim1.compute_state_hash(), sim4.compute_state_hash());
    CC_CHECK_EQ(sim1.micro_fauna().count(), sim4.micro_fauna().count());

    // Round-trip .ccworld persistence and verify exact bitwise continuation with flyers + micro-fauna!
    const auto bytes = cc::serialize_world(sim4);
    std::string err;
    auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err, 2U);
    CC_CHECK(loaded != nullptr);
    if (loaded) {
        CC_CHECK_EQ(loaded->compute_state_hash(), sim4.compute_state_hash());
        CC_CHECK_EQ(loaded->micro_fauna().count(), sim4.micro_fauna().count());

        sim4.step_n(60);
        loaded->step_n(60);
        CC_CHECK_EQ(loaded->compute_state_hash(), sim4.compute_state_hash());
        CC_CHECK_EQ(loaded->micro_fauna().count(), sim4.micro_fauna().count());
    }
}

void test_weather_hydration_desiccation_fog_and_thunder() {
    auto make_dry_arena = [](cc::WeatherMode wm) {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.sea_level = 0.05f;
        cfg.map_preset = cc::MapPreset::CanyonOasis;
        cfg.biome_target = cc::BiomeTarget::Desert;
        cfg.enable_weather = true;
        cfg.weather_mode = wm;
        cfg.weather_intensity = 1.5f;
        cfg.initial_entities = 0;
        cfg.max_entities = 32;
        cfg.enable_micro_fauna = false;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.desiccation_rate = 0.12f;
        cfg.num_threads = 1;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.seed = 31415ULL;
        return cfg;
    };

    // 1. Rain rehydrates a thirsty terrestrial creature, while Drought desiccates it faster than Clear.
    auto run_hydration_probe = [&](cc::WeatherMode wm) {
        cc::Simulation sim(make_dry_arena(wm));
        cc::EntitySpawnDesc d{};
        d.x = 256.0f;
        d.y = 256.0f;
        d.z = sim.fields().sample_height(256.0f, 256.0f) + 2.0f;
        d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        d.use_blueprint = true;
        d.blueprint = cc::make_archetype_genome(5U).blueprint; // QuadrupedGrazer
        d.traits = cc::make_archetype_genome(5U).traits;
        d.traits.aquatic_terrestrial = 0.35f; // Amphibian skin so desiccation is clearly visible
        d.initial_energy_ratio = 0.85f;
        const auto h = sim.spawn_entity(d);
        const uint32_t idx = sim.entities().resolve_dense(h);
        sim.entities_mut().hydration[idx] = 0.50f;
        sim.step_n(60);
        const uint32_t idx_after = sim.entities().resolve_dense(h);
        CC_CHECK(idx_after != cc::EntityHandle::kInvalidSlot);
        return sim.entities().hydration[idx_after];
    };

    const float hyd_rain = run_hydration_probe(cc::WeatherMode::PinnedRain);
    const float hyd_clear = run_hydration_probe(cc::WeatherMode::PinnedClear);
    const float hyd_drought = run_hydration_probe(cc::WeatherMode::PinnedDroughtHeatwave);
    CC_CHECK(hyd_rain > 0.55f);
    CC_CHECK(hyd_drought < hyd_clear);

    // 2. PinnedThunderstorm emits deterministic thunder acoustics + lightning flash without violating matter conservation.
    {
        cc::Simulation storm_sim(make_dry_arena(cc::WeatherMode::PinnedThunderstorm));
        const double m0 = storm_sim.compute_stats().total_matter;
        bool saw_flash_or_thunder = false;
        for (int t = 0; t < 240; ++t) {
            storm_sim.step();
            if (storm_sim.fields().weather_state().lightning_flash > 0.1f ||
                storm_sim.acoustics().count() > 0U) {
                saw_flash_or_thunder = true;
            }
        }
        CC_CHECK(saw_flash_or_thunder);
        const double m1 = storm_sim.compute_stats().total_matter;
        CC_CHECK(std::abs(m1 - m0) / std::max(m0, 1.0) < 1e-6);
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_wing_organ_and_shape_metrics);
    CC_RUN_TEST(test_emergent_wing_loading_flight);
    CC_RUN_TEST(test_gliding_and_updraft_soaring);
    CC_RUN_TEST(test_severed_wing_asymmetric_roll);
    CC_RUN_TEST(test_rock_overflight_3d);
    CC_RUN_TEST(test_all_14_archetypes_valid_and_viable);
    CC_RUN_TEST(test_micro_fauna_ecology_and_matter_conservation);
    CC_RUN_TEST(test_micro_fauna_and_flight_determinism_and_persistence);
    CC_RUN_TEST(test_weather_hydration_desiccation_fog_and_thunder);
    return cc_test::summary("test_flight_and_microfauna");
}
