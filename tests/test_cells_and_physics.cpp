#include "test_framework.hpp"

#include "cc/simulation.hpp"

#include <cmath>
#include <tuple>
#include <vector>

namespace {

cc::WorldConfig make_open_calm_config() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Toroidal;
    cfg.map_preset = cc::MapPreset::Archipelago;
    cfg.seed = 12345ULL;
    cfg.num_threads = 2;
    cfg.max_entities = 256;
    cfg.initial_entities = 0;
    cfg.enable_micro_fauna = false;
    cfg.initial_micro_fauna = 0;
    cfg.rock_threshold = 2.0f; // Open water (no rocks)
    cfg.sea_level = 0.95f;
    cfg.terrain_height_scale = 24.0f;
    cfg.current_strength = 0.0f;
    cfg.flow_drag = 0.0f;
    cfg.dt = 1.0f / 60.0f;
    cfg.basal_energy_burn = 0.15f;
    return cfg;
}

cc::SegmentGene mk_core(float len = cc::kSegRefLength, float rad = cc::kSegRefRadius) {
    cc::SegmentGene g{};
    g.parent_idx = -1;
    g.type = cc::OrganType::Core;
    g.length = len;
    g.radius_x = rad;
    g.radius_y = rad;
    return cc::sanitize_segment(g, true);
}

cc::SegmentGene mk_seg(
    int8_t parent,
    cc::OrganType type,
    float attach_u,
    float attach_yaw,
    float rest_yaw = 0.0f,
    float len = cc::kSegRefLength,
    float rad = cc::kSegRefRadius,
    uint8_t param = 0
) {
    cc::SegmentGene g{};
    g.parent_idx = parent;
    g.type = type;
    g.param = param;
    g.attach_u = attach_u;
    g.attach_yaw = attach_yaw;
    g.length = len;
    g.radius_x = rad;
    g.radius_y = rad;
    g.rest_yaw = rest_yaw;
    return g;
}

float seg_lx(const cc::BodyState& b, uint32_t k) {
    return b.poses[k].local_mid().x;
}

float seg_ly(const cc::BodyState& b, uint32_t k) {
    return b.poses[k].local_mid().y;
}

cc::EntitySpawnDesc make_manual_desc(
    const cc::BodyBlueprint& bp,
    float x,
    float y,
    float yaw = 0.0f,
    uint32_t grown = 0
) {
    cc::EntitySpawnDesc d{};
    d.x = x;
    d.y = y;
    d.yaw = yaw;
    d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
    d.use_blueprint = true;
    d.blueprint = cc::sanitize_blueprint(bp);
    d.initial_grown_segments = grown;
    d.drag_scale = 1.4f;
    d.use_traits_color = true;
    d.initial_energy_ratio = 0.6f;
    return d;
}

// 1. Muscle: directional thrust, off-center CoM lever-arm torque, differential steering & energy cost.
void test_muscle_thrust_and_off_center_torque() {
    cc::WorldConfig cfg = make_open_calm_config();
    cc::Simulation sim(cfg);

    // A: Asymmetric off-center Muscle on +Y side (ly > 0), pointing forward (+X).
    cc::BodyBlueprint bp_asym{};
    bp_asym.count = 3;
    bp_asym.segments[0] = mk_core();
    bp_asym.segments[1] = mk_seg(0, cc::OrganType::Fat, 0.5f, cc::kPi * 0.5f, 0.0f, 4.0f, 1.8f);
    bp_asym.segments[2] = mk_seg(1, cc::OrganType::Muscle, 1.0f, -cc::kPi * 0.5f, 0.0f, 4.0f, 1.8f);
    const auto h_asym = sim.spawn_entity(make_manual_desc(bp_asym, 100.0f, 100.0f));

    // B: Symmetric pair of off-center Muscles pointing forward (+X).
    cc::BodyBlueprint bp_sym = bp_asym;
    bp_sym.bilateral_symmetry = true;
    const auto h_sym = sim.spawn_entity(make_manual_desc(bp_sym, 250.0f, 100.0f));

    // C: Symmetric pair commanded to turn CCW (turn = +1, thrust = 0).
    const auto h_turn = sim.spawn_entity(make_manual_desc(bp_sym, 250.0f, 250.0f));

    // D: Idle identical twin of A (for energy cost comparison).
    const auto h_idle = sim.spawn_entity(make_manual_desc(bp_asym, 100.0f, 250.0f));

    // E: No muscles at all (Core + Fat) commanded to thrust -> zero acceleration.
    cc::BodyBlueprint bp_nomuscle{};
    bp_nomuscle.count = 2;
    bp_nomuscle.segments[0] = mk_core();
    bp_nomuscle.segments[1] = mk_seg(0, cc::OrganType::Fat, 1.0f, 0.0f);
    const auto h_nomuscle = sim.spawn_entity(make_manual_desc(bp_nomuscle, 400.0f, 100.0f));

    auto& pool = sim.entities_mut();
    pool.actuators[pool.resolve_dense(h_asym)].gait_drive = 1.0f;
    pool.actuators[pool.resolve_dense(h_sym)].gait_drive = 1.0f;
    pool.actuators[pool.resolve_dense(h_turn)].turn = 1.0f;
    pool.actuators[pool.resolve_dense(h_nomuscle)].gait_drive = 1.0f;
    pool.actuators[pool.resolve_dense(h_nomuscle)].turn = 1.0f;

    sim.step_n(15);

    const uint32_t ia = pool.resolve_dense(h_asym);
    const uint32_t is = pool.resolve_dense(h_sym);
    const uint32_t it = pool.resolve_dense(h_turn);
    const uint32_t ii = pool.resolve_dense(h_idle);
    const uint32_t in = pool.resolve_dense(h_nomuscle);

    CC_CHECK(pool.vx[ia] > 1.0f);
    CC_CHECK(pool.omega_yaw[ia] < -0.1f);
    CC_CHECK(pool.energy[ia] < pool.energy[ii]);

    CC_CHECK(pool.vx[is] > 2.0f);
    CC_CHECK_NEAR(pool.omega_yaw[is], 0.0f, 1e-4f);

    CC_CHECK(pool.omega_yaw[it] > 0.5f);

    CC_CHECK_NEAR(pool.vx[in], 0.0f, 1e-6f);
    CC_CHECK_NEAR(pool.vy[in], 0.0f, 1e-6f);
    CC_CHECK_NEAR(pool.omega_yaw[in], 0.0f, 1e-6f);
}

// 2. Spike velocity & mass scaling + Armor damage reduction + rigid impulse.
void test_spike_velocity_mass_scaling_and_armor_reduction() {
    auto run_impact = [](float approach_speed, bool heavy_attacker, cc::OrganType target_type) {
        cc::WorldConfig cfg = make_open_calm_config();
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_att{};
        bp_att.count = heavy_attacker ? 5 : 2;
        bp_att.segments[0] = mk_core(4.5f, 3.0f);
        bp_att.segments[1] = mk_seg(0, cc::OrganType::Spike, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);
        if (heavy_attacker) {
            bp_att.segments[2] = mk_seg(0, cc::OrganType::Armor, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f);
            bp_att.segments[3] = mk_seg(0, cc::OrganType::Armor, 0.5f, cc::kPi * 0.5f, 0.0f, 4.5f, 3.0f);
            bp_att.segments[4] = mk_seg(0, cc::OrganType::Armor, 0.5f, -cc::kPi * 0.5f, 0.0f, 4.5f, 3.0f);
        }
        auto d_att = make_manual_desc(bp_att, 200.0f, 200.0f, 0.0f);
        d_att.vx = approach_speed;

        cc::BodyBlueprint bp_def{};
        bp_def.count = 2;
        bp_def.segments[0] = mk_core(4.5f, 3.0f);
        bp_def.segments[1] = mk_seg(0, target_type, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f);
        auto d_def = make_manual_desc(bp_def, 250.0f, 200.0f, 0.0f);
        d_def.vx = 0.0f;

        const auto ha = sim.spawn_entity(d_att);
        const auto hd = sim.spawn_entity(d_def);

        auto& pool = sim.entities_mut();
        const uint32_t ia0 = pool.resolve_dense(ha);
        const uint32_t id0 = pool.resolve_dense(hd);
        const float spike_wx = pool.x[ia0] + seg_lx(pool.body[ia0], 1);
        const float touch_sep = 3.0f + 3.0f - 1.5f;
        pool.x[id0] = spike_wx + touch_sep - seg_lx(pool.body[id0], 1);

        const float hp_before = pool.body[id0].segment_hp[1];
        sim.step();

        const uint32_t ia1 = sim.entities().resolve_dense(ha);
        const uint32_t id1 = sim.entities().resolve_dense(hd);
        const float hp_after = sim.entities().body[id1].segment_hp[1];
        const float def_vx = sim.entities().vx[id1];
        const float att_vx = sim.entities().vx[ia1];
        return std::tuple<float, float, float>{hp_before - hp_after, att_vx, def_vx};
    };

    const auto [dmg_slow, att_vx_slow, def_vx_slow] = run_impact(10.0f, false, cc::OrganType::Fat);
    const auto [dmg_fast, att_vx_fast, def_vx_fast] = run_impact(65.0f, false, cc::OrganType::Fat);
    const auto [dmg_heavy, att_vx_heavy, def_vx_heavy] = run_impact(65.0f, true, cc::OrganType::Fat);
    const auto [dmg_armor, att_vx_armor, def_vx_armor] = run_impact(65.0f, false, cc::OrganType::Armor);
    (void)att_vx_slow; (void)def_vx_slow; (void)att_vx_heavy; (void)def_vx_heavy;
    (void)att_vx_armor; (void)def_vx_armor;

    CC_CHECK(dmg_slow > 0.5f);
    CC_CHECK(dmg_fast > dmg_slow * 1.5f);
    CC_CHECK(dmg_heavy > dmg_fast * 1.4f);
    CC_CHECK(dmg_armor > 0.0f);
    CC_CHECK(dmg_armor < dmg_fast * 0.40f);
    CC_CHECK(def_vx_fast > 15.0f);
    CC_CHECK(att_vx_fast < 50.0f);
}

// 3. Mouth: diet-tuned plant grazing, detritus scavenging, and biting enemy segments for ATP energy.
void test_mouth_diet_grazing_scavenging_and_biting() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.initial_plant_biomass = 1.5f;
    cfg.plant_growth_rate = 0.0f;
    cfg.detritus_decay_rate = 0.0f;
    cfg.basal_energy_burn = 0.0f;
    cc::Simulation sim(cfg);

    for (float& d : sim.fields_mut().detritus_mut()) {
        d = 1.5f;
    }

    cc::BodyBlueprint bp_mouth{};
    bp_mouth.count = 2;
    bp_mouth.segments[0] = mk_core(4.5f, 3.0f);
    bp_mouth.segments[1] = mk_seg(0, cc::OrganType::Mouth, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);

    auto clear_detr_at = [&](float wx, float wy) {
        int gx = 0, gy = 0;
        sim.fields().world_to_grid(wx, wy, gx, gy);
        sim.fields_mut().detritus_mut()[sim.fields().index_of(gx, gy)] = 0.0f;
    };
    auto clear_plant_at = [&](float wx, float wy) {
        int gx = 0, gy = 0;
        sim.fields().world_to_grid(wx, wy, gx, gy);
        sim.fields_mut().plant_biomass_mut()[sim.fields().index_of(gx, gy)] = 0.0f;
    };

    clear_detr_at(80.0f, 80.0f);
    clear_detr_at(160.0f, 80.0f);
    auto d_herb_p = make_manual_desc(bp_mouth, 84.0f, 84.0f);
    d_herb_p.traits.diet = 0.0f;
    d_herb_p.initial_energy_ratio = 0.25f;
    auto d_carn_p = make_manual_desc(bp_mouth, 164.0f, 84.0f);
    d_carn_p.traits.diet = 1.0f;
    d_carn_p.initial_energy_ratio = 0.25f;

    clear_plant_at(80.0f, 200.0f);
    clear_plant_at(160.0f, 200.0f);
    auto d_herb_d = make_manual_desc(bp_mouth, 84.0f, 204.0f);
    d_herb_d.traits.diet = 0.0f;
    d_herb_d.initial_energy_ratio = 0.25f;
    auto d_carn_d = make_manual_desc(bp_mouth, 164.0f, 204.0f);
    d_carn_d.traits.diet = 1.0f;
    d_carn_d.initial_energy_ratio = 0.25f;

    clear_plant_at(320.0f, 320.0f);
    clear_detr_at(320.0f, 320.0f);
    auto d_biter = make_manual_desc(bp_mouth, 316.0f, 320.0f, 0.0f);
    d_biter.traits.diet = 1.0f;
    d_biter.initial_energy_ratio = 0.25f;
    cc::BodyBlueprint bp_prey{};
    bp_prey.count = 2;
    bp_prey.segments[0] = mk_core(4.5f, 3.0f);
    bp_prey.segments[1] = mk_seg(0, cc::OrganType::Fat, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f);
    auto d_prey = make_manual_desc(bp_prey, 324.0f, 320.0f, 0.0f);

    const auto h_hp = sim.spawn_entity(d_herb_p);
    const auto h_cp = sim.spawn_entity(d_carn_p);
    const auto h_hd = sim.spawn_entity(d_herb_d);
    const auto h_cd = sim.spawn_entity(d_carn_d);
    const auto h_bt = sim.spawn_entity(d_biter);
    const auto h_pr = sim.spawn_entity(d_prey);

    auto& pool = sim.entities_mut();
    for (auto h : {h_hp, h_cp, h_hd, h_cd, h_bt}) {
        pool.actuators[pool.resolve_dense(h)].ingest = 1.0f;
    }

    const float biter_e0 = pool.energy[pool.resolve_dense(h_bt)];
    const float prey_hp0 = pool.body[pool.resolve_dense(h_pr)].segment_hp[1];

    sim.step_n(20);

    CC_CHECK(pool.energy[pool.resolve_dense(h_hp)] > pool.energy[pool.resolve_dense(h_cp)] + 0.5f);
    CC_CHECK(pool.energy[pool.resolve_dense(h_cd)] > pool.energy[pool.resolve_dense(h_hd)] + 0.5f);
    CC_CHECK(pool.body[pool.resolve_dense(h_pr)].segment_hp[1] < prey_hp0 - 0.2f);
    CC_CHECK(pool.energy[pool.resolve_dense(h_bt)] > biter_e0 + 0.2f);
}

// 4. Venom: offensive injection, toxin_resistance mitigation, ongoing HP/energy drain, and defensive poison on bite.
void test_venom_injection_defensive_poison_and_resistance() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.basal_energy_burn = 0.0f;
    cfg.cell_regen_rate = 0.0f;
    cc::Simulation sim(cfg);

    cc::BodyBlueprint bp_venom{};
    bp_venom.count = 2;
    bp_venom.segments[0] = mk_core(4.5f, 3.0f);
    bp_venom.segments[1] = mk_seg(0, cc::OrganType::Venom, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);

    cc::BodyBlueprint bp_victim{};
    bp_victim.count = 2;
    bp_victim.segments[0] = mk_core(4.5f, 3.0f);
    bp_victim.segments[1] = mk_seg(0, cc::OrganType::Fat, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f);

    auto d_v1 = make_manual_desc(bp_venom, 100.0f, 100.0f);
    auto d_t1 = make_manual_desc(bp_victim, 108.0f, 100.0f);
    d_t1.traits.toxin_resistance = 0.0f;

    auto d_v2 = make_manual_desc(bp_venom, 100.0f, 250.0f);
    auto d_t2 = make_manual_desc(bp_victim, 108.0f, 250.0f);
    d_t2.traits.toxin_resistance = 0.90f;

    cc::BodyBlueprint bp_biter{};
    bp_biter.count = 2;
    bp_biter.segments[0] = mk_core(4.5f, 3.0f);
    bp_biter.segments[1] = mk_seg(0, cc::OrganType::Mouth, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);
    auto d_biter = make_manual_desc(bp_biter, 300.0f, 100.0f);
    d_biter.traits.diet = 1.0f;
    d_biter.traits.toxin_resistance = 0.0f;

    cc::BodyBlueprint bp_def_venom{};
    bp_def_venom.count = 2;
    bp_def_venom.segments[0] = mk_core(4.5f, 3.0f);
    bp_def_venom.segments[1] = mk_seg(0, cc::OrganType::Venom, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f);
    auto d_def_v = make_manual_desc(bp_def_venom, 308.0f, 100.0f);

    const auto hv1 = sim.spawn_entity(d_v1);
    const auto ht1 = sim.spawn_entity(d_t1);
    const auto hv2 = sim.spawn_entity(d_v2);
    const auto ht2 = sim.spawn_entity(d_t2);
    const auto hbt = sim.spawn_entity(d_biter);
    const auto hdv = sim.spawn_entity(d_def_v);
    (void)hdv;

    auto& pool = sim.entities_mut();
    pool.actuators[pool.resolve_dense(hv1)].venom = 1.0f;
    pool.actuators[pool.resolve_dense(hv2)].venom = 1.0f;
    pool.actuators[pool.resolve_dense(hbt)].ingest = 1.0f;

    const float hp1_before = pool.body[pool.resolve_dense(ht1)].segment_hp[0];
    sim.step_n(30);

    const uint32_t i1 = pool.resolve_dense(ht1);
    const uint32_t i2 = pool.resolve_dense(ht2);
    const uint32_t ib = pool.resolve_dense(hbt);

    CC_CHECK(pool.toxin_load[i1] > 0.5f);
    CC_CHECK(pool.toxin_load[i1] > pool.toxin_load[i2] * 4.0f);
    CC_CHECK(pool.body[i1].segment_hp[0] < hp1_before - 0.1f);
    CC_CHECK(pool.body[i1].segment_hp[0] < pool.body[i2].segment_hp[0]);
    CC_CHECK(pool.toxin_load[ib] > 0.5f);
}

// 5. Eye: directional cone FOV, biome camouflage contrast, and rock occlusion.
void test_eye_vision_cone_rock_occlusion_and_biome_camouflage() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.eye_vision_range = 100.0f;
    cfg.eye_half_fov = 0.7f;
    cc::Simulation sim(cfg);

    cc::BodyBlueprint bp_eye{};
    bp_eye.count = 2;
    bp_eye.segments[0] = mk_core();
    bp_eye.segments[1] = mk_seg(0, cc::OrganType::Eye, 1.0f, 0.0f);

    cc::BodyBlueprint bp_target{};
    bp_target.count = 1;
    bp_target.segments[0] = mk_core();

    const auto h_obs = sim.spawn_entity(make_manual_desc(bp_eye, 200.0f, 200.0f, 0.0f));

    auto d_behind = make_manual_desc(bp_target, 150.0f, 200.0f);
    d_behind.traits.base_r = 1.0f; d_behind.traits.base_g = 0.0f; d_behind.traits.base_b = 0.0f;
    (void)sim.spawn_entity(d_behind);

    float bg_r = 0.0f, bg_g = 0.0f, bg_b = 0.0f;
    sim.fields().sample_biome_color(269.0f, 200.0f, bg_r, bg_g, bg_b);
    auto d_camo = make_manual_desc(bp_target, 269.0f, 200.0f);
    d_camo.traits.base_r = bg_r;
    d_camo.traits.base_g = bg_g;
    d_camo.traits.base_b = bg_b;
    const auto h_camo = sim.spawn_entity(d_camo);

    sim.step();

    const cc::VisionReading v_camo = sim.entities().vision[sim.entities().resolve_dense(h_obs)].primary;
    CC_CHECK(v_camo.target_class == cc::VisionTargetClass::None);

    auto& pool = sim.entities_mut();
    const uint32_t ic = pool.resolve_dense(h_camo);
    pool.actuators[ic].color_shift_r = 1.0f;
    pool.actuators[ic].color_glow = 1.0f;
    sim.step();
    sim.step();

    const cc::VisionReading v_glow = sim.entities().vision[sim.entities().resolve_dense(h_obs)].primary;
    CC_CHECK(v_glow.target_class == cc::VisionTargetClass::Creature);
    CC_CHECK(v_glow.contrast > 0.35f);
    CC_CHECK(v_glow.distance < 0.75f);
    CC_CHECK_NEAR(v_glow.rel_angle, 0.0f, 0.15f);

    cc::WorldConfig rcfg = make_open_calm_config();
    rcfg.rock_threshold = 0.55f;
    rcfg.eye_vision_range = 128.0f;
    cc::Simulation rsim(rcfg);

    int found_rx = -1, found_ry = -1;
    const auto& fg = rsim.fields();
    for (int gy = 2; gy < static_cast<int>(fg.height()) - 2; ++gy) {
        for (int gx = 3; gx < static_cast<int>(fg.width()) - 4; ++gx) {
            if (!fg.is_rock_cell(gx - 2, gy) && !fg.is_rock_cell(gx - 1, gy) &&
                fg.is_rock_cell(gx, gy) && !fg.is_rock_cell(gx + 2, gy)) {
                found_rx = gx;
                found_ry = gy;
                break;
            }
        }
        if (found_rx >= 0) break;
    }
    CC_CHECK(found_rx >= 0);
    if (found_rx >= 0) {
        const float cy = (static_cast<float>(found_ry) + 0.5f) * fg.cell_height();
        const float obs_x = (static_cast<float>(found_rx) - 1.5f) * fg.cell_width();
        const float tgt_x = (static_cast<float>(found_rx) + 2.5f) * fg.cell_width();
        const auto h_robs = rsim.spawn_entity(make_manual_desc(bp_eye, obs_x, cy, 0.0f));
        auto d_rtgt = make_manual_desc(bp_target, tgt_x, cy);
        d_rtgt.traits.base_r = 1.0f; d_rtgt.traits.base_g = 0.1f; d_rtgt.traits.base_b = 0.1f;
        (void)rsim.spawn_entity(d_rtgt);

        rsim.step();
        const cc::VisionReading vr = rsim.entities().vision[rsim.entities().resolve_dense(h_robs)].primary;
        CC_CHECK(vr.target_class == cc::VisionTargetClass::Rock);
    }
}

// 6. Photosynthesizer day/night energy generation & Fat energy storage expansion.
void test_photosynthesizer_day_night_and_fat_storage() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.day_length_ticks = 200;
    cfg.season_length_ticks = 2000;
    cfg.dt = 1.0f / 30.0f;
    cfg.basal_energy_burn = 0.04f;
    cfg.photosynthesis_rate = 3.0f;
    cc::Simulation sim(cfg);

    cc::BodyBlueprint bp_auto{};
    bp_auto.count = 3;
    bp_auto.segments[0] = mk_core();
    bp_auto.segments[1] = mk_seg(0, cc::OrganType::Photosynthesizer, 0.5f, 1.0f);
    bp_auto.segments[2] = mk_seg(0, cc::OrganType::Photosynthesizer, 0.5f, -1.0f);

    cc::BodyBlueprint bp_fat = bp_auto;
    bp_fat.count = 4;
    bp_fat.segments[3] = mk_seg(0, cc::OrganType::Fat, 0.0f, cc::kPi);

    auto d_auto = make_manual_desc(bp_auto, 200.0f, 200.0f);
    d_auto.initial_energy_ratio = 0.3f;
    auto d_fat = make_manual_desc(bp_fat, 300.0f, 200.0f);
    d_fat.initial_energy_ratio = 0.3f;

    const auto h_auto = sim.spawn_entity(d_auto);
    const auto h_fat = sim.spawn_entity(d_fat);

    const float max_e_auto = sim.entities().max_energy[sim.entities().resolve_dense(h_auto)];
    const float max_e_fat = sim.entities().max_energy[sim.entities().resolve_dense(h_fat)];
    CC_CHECK_NEAR(max_e_fat - max_e_auto, cc::organ_spec(cc::OrganType::Fat).energy_capacity, 1e-4f);

    sim.step_n(30);
    const float e_day_start = sim.entities().energy[sim.entities().resolve_dense(h_auto)];
    sim.step_n(40);
    const float e_day_end = sim.entities().energy[sim.entities().resolve_dense(h_auto)];
    const float day_gain = e_day_end - e_day_start;

    sim.step_n(60);
    const float e_night_start = sim.entities().energy[sim.entities().resolve_dense(h_auto)];
    sim.step_n(40);
    const float e_night_end = sim.entities().energy[sim.entities().resolve_dense(h_auto)];
    const float night_gain = e_night_end - e_night_start;

    CC_CHECK(day_gain > 0.5f);
    CC_CHECK(day_gain > night_gain * 5.0f);
}

// 7. Pheromone Gland: 3 independent channels emitted at gland positions with energy cost.
void test_pheromone_gland_3_channels() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.basal_energy_burn = 0.0f;
    cc::Simulation sim(cfg);

    cc::BodyBlueprint bp{};
    bp.count = 4;
    bp.segments[0] = mk_core();
    bp.segments[1] = mk_seg(0, cc::OrganType::PheromoneGland, 1.0f, 0.0f, 0.0f, 4.5f, 1.8f, 0);
    bp.segments[2] = mk_seg(0, cc::OrganType::PheromoneGland, 0.5f, cc::kPi * 0.5f, 0.0f, 4.5f, 1.8f, 1);
    bp.segments[3] = mk_seg(0, cc::OrganType::PheromoneGland, 0.0f, cc::kPi, 0.0f, 4.5f, 1.8f, 2);

    const auto h = sim.spawn_entity(make_manual_desc(bp, 256.0f, 256.0f));
    auto& pool = sim.entities_mut();
    const uint32_t idx = pool.resolve_dense(h);
    pool.actuators[idx].pheromone_emit = {1.0f, 0.5f, 0.8f};
    const float e_before = pool.energy[idx];

    sim.step_n(10);

    CC_CHECK(sim.fields().sample_pheromone(0, 260.0f, 256.0f) > 0.5f);
    CC_CHECK(sim.fields().sample_pheromone(1, 256.0f, 260.0f) > 0.2f);
    CC_CHECK(sim.fields().sample_pheromone(2, 252.0f, 256.0f) > 0.4f);
    CC_CHECK(pool.energy[pool.resolve_dense(h)] < e_before);
}

// 8. Grip / Parasite Latch: rock anchoring against water current & host latching + energy siphon.
void test_grip_rock_anchoring_and_host_parasitism() {
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.topology = cc::Topology::Bounded;
        cfg.current_strength = 35.0f;
        cfg.flow_drag = 1.5f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_grip{};
        bp_grip.count = 2;
        bp_grip.segments[0] = mk_core(4.5f, 3.0f);
        bp_grip.segments[1] = mk_seg(0, cc::OrganType::Grip, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f);

        auto d_anchor = make_manual_desc(bp_grip, 8.0f, 180.0f, 0.0f);
        d_anchor.vy = 25.0f;
        auto d_free = make_manual_desc(bp_grip, 8.0f, 320.0f, 0.0f);
        d_free.vy = 25.0f;

        const auto h_anchor = sim.spawn_entity(d_anchor);
        const auto h_free = sim.spawn_entity(d_free);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h_anchor)].latch = 1.0f;
        pool.actuators[pool.resolve_dense(h_free)].latch = 0.0f;

        sim.step_n(45);

        const uint32_t ia = pool.resolve_dense(h_anchor);
        const uint32_t ifree = pool.resolve_dense(h_free);
        const float drift_anchor = std::hypot(pool.x[ia] - 8.0f, pool.y[ia] - 180.0f);
        const float drift_free = std::hypot(pool.x[ifree] - 8.0f, pool.y[ifree] - 320.0f);

        CC_CHECK(pool.latch_type[ia] == cc::LatchType::Rock);
        CC_CHECK(pool.latch_type[ifree] == cc::LatchType::None);
        CC_CHECK(drift_anchor < drift_free * 0.35f);
    }

    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_para{};
        bp_para.count = 2;
        bp_para.segments[0] = mk_core(4.5f, 1.8f);
        bp_para.segments[1] = mk_seg(0, cc::OrganType::Grip, 1.0f, 0.0f, 0.0f, 4.5f, 1.8f);

        cc::BodyBlueprint bp_host{};
        bp_host.count = 3;
        bp_host.segments[0] = mk_core(4.5f, 1.8f);
        bp_host.segments[1] = mk_seg(0, cc::OrganType::Fat, 0.0f, cc::kPi, 0.0f, 4.5f, 1.8f);
        bp_host.segments[2] = mk_seg(0, cc::OrganType::Muscle, 1.0f, 0.0f, 0.0f, 4.5f, 1.8f);

        auto d_para = make_manual_desc(bp_para, 200.0f, 200.0f);
        d_para.initial_energy_ratio = 0.25f;
        auto d_host = make_manual_desc(bp_host, 209.0f, 200.0f);
        d_host.initial_energy_ratio = 0.90f;

        const auto hp = sim.spawn_entity(d_para);
        const auto hh = sim.spawn_entity(d_host);

        auto& pool = sim.entities_mut();
        const uint32_t ip0 = pool.resolve_dense(hp);
        const uint32_t ih0 = pool.resolve_dense(hh);
        pool.x[ih0] = (pool.x[ip0] + seg_lx(pool.body[ip0], 1)) + 2.5f - seg_lx(pool.body[ih0], 1);
        pool.actuators[pool.resolve_dense(hp)].latch = 1.0f;
        pool.actuators[pool.resolve_dense(hh)].gait_drive = 1.0f;

        const float para_e0 = pool.energy[pool.resolve_dense(hp)];
        const float host_e0 = pool.energy[pool.resolve_dense(hh)];

        sim.step_n(90);

        const uint32_t ip = pool.resolve_dense(hp);
        const uint32_t ih = pool.resolve_dense(hh);

        CC_CHECK(pool.latch_type[ip] == cc::LatchType::Host);
        CC_CHECK(pool.energy[ip] > para_e0 + 0.8f);
        CC_CHECK(pool.energy[ih] < host_e0 - 1.0f);
        CC_CHECK(pool.x[ih] > 215.0f);
        CC_CHECK(pool.x[ip] > 205.0f);
        CC_CHECK(std::abs(pool.x[ih] - pool.x[ip]) < 20.0f);

        pool.actuators[ip].latch = 0.0f;
        sim.step();
        CC_CHECK(pool.latch_type[pool.resolve_dense(hp)] == cc::LatchType::None);
    }
}

// 9. Spore / Egg Sac: propagule launch, current drift, germination, and strict matter conservation.
void test_spore_sac_launch_current_drift_and_germination() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.current_strength = 20.0f;
    cfg.flow_drag = 1.0f;
    cfg.spore_min_drift_ticks = 30;
    cfg.spore_max_drift_ticks = 90;
    cfg.basal_energy_burn = 0.05f;
    cc::Simulation sim(cfg);

    const auto bp_auto = cc::make_kelp_autotroph_blueprint();
    auto d_parent = make_manual_desc(bp_auto, 256.0f, 256.0f, 0.0f, 0);
    d_parent.initial_energy_ratio = 0.95f;
    d_parent.traits.spore_energy_ratio = 0.70f;
    const auto h_parent = sim.spawn_entity(d_parent);

    auto& pool = sim.entities_mut();
    pool.actuators[pool.resolve_dense(h_parent)].want_spore = true;

    const double matter_before = sim.compute_stats().total_matter;
    const float parent_e0 = pool.energy[pool.resolve_dense(h_parent)];

    sim.step();

    CC_CHECK_EQ(pool.count(), 2U);
    CC_CHECK_EQ(sim.compute_stats().total_spores_launched, 1ULL);
    CC_CHECK(pool.energy[pool.resolve_dense(h_parent)] < parent_e0 - cfg.spore_launch_energy * 0.5f);
    CC_CHECK(pool.spore_cooldown[pool.resolve_dense(h_parent)] > 0U);

    uint32_t spore_idx = (pool.resolve_dense(h_parent) == 0U) ? 1U : 0U;
    const cc::EntityHandle h_spore = pool.handle_at(spore_idx);
    CC_CHECK((pool.flags[spore_idx] & cc::kEntityFlagSpore) != 0U);
    CC_CHECK_EQ(pool.body[spore_idx].grown_count, 1U);
    CC_CHECK_EQ(pool.parent_id[spore_idx], pool.id[pool.resolve_dense(h_parent)]);

    pool.actuators[pool.resolve_dense(h_parent)].want_spore = false;
    const float sx0 = pool.x[spore_idx];
    const float sy0 = pool.y[spore_idx];

    sim.step_n(cfg.spore_min_drift_ticks + 15U);

    const uint32_t si = pool.resolve_dense(h_spore);
    CC_CHECK(si != cc::EntityHandle::kInvalidSlot);
    const float drift = std::hypot(pool.x[si] - sx0, pool.y[si] - sy0);
    CC_CHECK(drift > 5.0f);
    CC_CHECK((pool.flags[si] & cc::kEntityFlagSpore) == 0U);

    const double matter_after = sim.compute_stats().total_matter;
    CC_CHECK(std::abs(matter_after - matter_before) / matter_before < 1e-4);
}

// 10. Segment-by-segment growth from 1-segment zygote + severing & disconnection pruning + matter conservation.
void test_cell_by_cell_growth_severing_and_matter_conservation() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.initial_dissolved_nutrient = 2.0f;
    cfg.initial_plant_biomass = 1.5f;
    cfg.basal_energy_burn = 0.05f;
    cfg.cell_growth_energy_cost = 4.0f;
    cfg.graze_rate = 1.5f;
    cc::Simulation sim(cfg);

    cc::BodyBlueprint bp{};
    bp.count = 5;
    bp.segments[0] = mk_core();
    bp.segments[1] = mk_seg(0, cc::OrganType::Mouth, 1.0f, 0.0f);
    bp.segments[2] = mk_seg(1, cc::OrganType::Muscle, 1.0f, 0.0f);
    bp.segments[3] = mk_seg(2, cc::OrganType::Spike, 1.0f, 0.0f);
    bp.segments[4] = mk_seg(0, cc::OrganType::Fat, 0.0f, cc::kPi);

    {
        int gx = 0, gy = 0;
        sim.fields().world_to_grid(256.0f, 256.0f, gx, gy);
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                sim.fields_mut().plant_biomass_mut()[sim.fields().index_of(gx + dx, gy + dy)] = 5.0f;
            }
        }
    }
    auto d = make_manual_desc(bp, 256.0f, 256.0f, 0.0f, 1U);
    d.initial_energy_ratio = 0.95f;
    d.traits.growth_energy_ratio = 0.50f;
    const auto h = sim.spawn_entity(d);

    auto& pool = sim.entities_mut();
    pool.actuators[pool.resolve_dense(h)].ingest = 1.0f;

    const double matter0 = sim.compute_stats().total_matter;
    const float mass0 = pool.mass[pool.resolve_dense(h)];
    const float inertia0 = pool.inertia[pool.resolve_dense(h)];

    sim.step_n(120);

    const uint32_t idx = pool.resolve_dense(h);
    CC_CHECK(pool.body[idx].grown_count >= 4U);
    CC_CHECK(pool.mass[idx] > mass0 * 2.5f);
    CC_CHECK(pool.inertia[idx] > inertia0 * 4.0f);
    CC_CHECK(sim.compute_stats().total_cells_grown >= 3ULL);

    const double matter1 = sim.compute_stats().total_matter;
    CC_CHECK(std::abs(matter1 - matter0) / matter0 < 1e-4);

    // Live combat severing + subtree disconnection pruning + matter conservation!
    cc::WorldConfig scfg = make_open_calm_config();
    scfg.basal_energy_burn = 0.0f;
    scfg.cell_regen_rate = 0.0f;
    scfg.cell_growth_energy_cost = 1000.0f; // Isolate severing & pruning from immediate next-tick regrowth
    scfg.spike_base_damage = 16.0f;
    scfg.detritus_decay_rate = 0.0f;
    scfg.plant_growth_rate = 0.0f;
    cc::Simulation ssim(scfg);

    cc::BodyBlueprint bp_chain{};
    bp_chain.count = 4;
    bp_chain.segments[0] = mk_core(4.5f, 3.0f);
    bp_chain.segments[1] = mk_seg(0, cc::OrganType::Eye, 0.0f, cc::kPi, 0.0f, 4.5f, 2.2f);
    bp_chain.segments[2] = mk_seg(1, cc::OrganType::Fat, 1.0f, 0.0f, 0.0f, 4.5f, 2.5f);
    bp_chain.segments[3] = mk_seg(2, cc::OrganType::Spike, 1.0f, 0.0f, 0.0f, 4.5f, 2.5f);

    cc::BodyBlueprint bp_ram{};
    bp_ram.count = 2;
    bp_ram.segments[0] = mk_core(4.5f, 3.0f);
    bp_ram.segments[1] = mk_seg(0, cc::OrganType::Spike, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);

    auto d_chain = make_manual_desc(bp_chain, 260.0f, 260.0f, 0.0f, 0);
    const auto h_chain = ssim.spawn_entity(d_chain);
    const uint32_t ic0 = ssim.entities().resolve_dense(h_chain);
    const float eye_wx = ssim.entities().x[ic0] + seg_lx(ssim.entities().body[ic0], 1);
    const float eye_wy = ssim.entities().y[ic0] + seg_ly(ssim.entities().body[ic0], 1);

    auto d_ram = make_manual_desc(bp_ram, eye_wx, eye_wy - 6.0f, cc::kPi * 0.5f, 0);
    d_ram.vy = 55.0f;
    const auto h_ram = ssim.spawn_entity(d_ram);
    {
        auto& spl = ssim.entities_mut();
        const uint32_t ir0 = spl.resolve_dense(h_ram);
        // Place rammer's Spike directly overlapping victim's Eye segment cleanly along +Y!
        spl.y[ir0] = eye_wy - (2.2f + 3.0f - 1.5f) - seg_lx(spl.body[ir0], 1);
    }

    const double smatter0 = ssim.compute_stats().total_matter;
    const double detr0 = ssim.compute_stats().detritus;

    ssim.step_n(3);

    const uint32_t ic1 = ssim.entities().resolve_dense(h_chain);
    CC_CHECK(ic1 != cc::EntityHandle::kInvalidSlot);
    CC_CHECK_EQ(ssim.entities().body[ic1].grown_count, 1U);
    CC_CHECK(ssim.compute_stats().total_cells_severed >= 3ULL);
    CC_CHECK(ssim.compute_stats().detritus > detr0 + 0.5);
    const double smatter1 = ssim.compute_stats().total_matter;
    CC_CHECK(std::abs(smatter1 - smatter0) / smatter0 < 1e-4);
}

// 11. Dormancy / Torpor & Active Coloration.
void test_active_coloration_and_dormancy() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.basal_energy_burn = 1.0f;
    cfg.dormancy_upkeep_scale = 0.15f;
    cc::Simulation sim(cfg);

    cc::BodyBlueprint bp{};
    bp.count = 3;
    bp.segments[0] = mk_core();
    bp.segments[1] = mk_seg(0, cc::OrganType::Muscle, 1.0f, 0.0f);
    bp.segments[2] = mk_seg(0, cc::OrganType::Eye, 0.8f, 0.0f);

    auto d_act = make_manual_desc(bp, 100.0f, 200.0f);
    d_act.traits.base_r = 0.2f; d_act.traits.base_g = 0.2f; d_act.traits.base_b = 0.2f;
    d_act.initial_energy_ratio = 0.8f;

    auto d_dorm = d_act;
    d_dorm.x = 300.0f;

    const auto ha = sim.spawn_entity(d_act);
    const auto hd = sim.spawn_entity(d_dorm);

    auto& pool = sim.entities_mut();
    const uint32_t ia0 = pool.resolve_dense(ha);
    const uint32_t id0 = pool.resolve_dense(hd);

    pool.actuators[ia0].gait_drive = 1.0f;
    pool.actuators[ia0].color_shift_r = 1.0f;
    pool.actuators[ia0].color_glow = 1.0f;

    pool.actuators[id0].gait_drive = 1.0f;
    pool.actuators[id0].color_shift_r = 1.0f;
    pool.actuators[id0].color_glow = 1.0f;
    pool.actuators[id0].want_dormant = true;

    const float e0 = pool.energy[ia0];
    sim.step_n(40);

    const uint32_t ia = pool.resolve_dense(ha);
    const uint32_t id = pool.resolve_dense(hd);

    CC_CHECK((pool.flags[id] & cc::kEntityFlagDormant) != 0U);
    CC_CHECK(pool.vx[ia] > 2.0f);
    CC_CHECK_NEAR(pool.vx[id], 0.0f, 1e-4f);
    CC_CHECK(pool.color_r[ia] > 0.85f);
    CC_CHECK_NEAR(pool.color_r[id], 0.2f, 1e-5f);

    const float burn_active = e0 - pool.energy[ia];
    const float burn_dormant = e0 - pool.energy[id];
    CC_CHECK(burn_dormant > 0.0f);
    CC_CHECK(burn_dormant < burn_active * 0.25f);
}

// 12. Conservative current advection of dissolved nutrients & detritus in FieldGrid.
void test_field_grid_current_advection_conservatively_drifts_matter() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.current_strength = 28.0f;
    cfg.nutrient_diffusion = 0.0f;
    cfg.plant_growth_rate = 0.0f;
    cfg.detritus_decay_rate = 0.0f;
    cfg.initial_dissolved_nutrient = 0.0f;
    cfg.initial_plant_biomass = 0.0f;
    cfg.nutrient_advection = 0.5f;
    cfg.detritus_advection = 0.5f;
    cfg.dt = 0.05f;

    cc::FieldGrid grid;
    grid.init(cfg);

    uint32_t hot_idx = 0;
    float best_spd = -1.0f;
    for (uint32_t i = 0; i < grid.cell_count(); ++i) {
        const float spd = std::hypot(grid.flow_vx()[i], grid.flow_vy()[i]);
        if (spd > best_spd) {
            best_spd = spd;
            hot_idx = i;
        }
    }
    CC_CHECK(best_spd > 10.0f);

    grid.dissolved_nutrient_mut()[hot_idx] = 10.0f;
    grid.detritus_mut()[hot_idx] = 10.0f;

    const cc::MatterSummary before = grid.compute_matter_summary();
    cc::ThreadPool pool(4);
    for (uint64_t t = 0; t < 40; ++t) {
        grid.step(t, cfg.dt, &pool);
    }
    const cc::MatterSummary after = grid.compute_matter_summary();

    CC_CHECK(grid.dissolved_nutrient()[hot_idx] < 6.0f);
    CC_CHECK(grid.detritus()[hot_idx] < 6.0f);
    CC_CHECK(std::abs(after.dissolved_nutrient - before.dissolved_nutrient) / before.dissolved_nutrient < 1e-5);
    CC_CHECK(std::abs(after.detritus - before.detritus) / before.detritus < 1e-5);
}

// 13. Eye off-axis rock occlusion, Food (detritus) vision, and Toroidal seam vision/collision/latch.
void test_eye_off_axis_rock_occlusion_food_and_toroidal_seam() {
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.rock_threshold = 0.55f;
        cfg.eye_vision_range = 140.0f;
        cfg.eye_half_fov = 0.85f;
        cc::Simulation sim(cfg);

        int base_gx = -1, base_gy = -1;
        const auto& fg = sim.fields();
        for (int gy = 3; gy < static_cast<int>(fg.height()) - 5; ++gy) {
            for (int gx = 4; gx < static_cast<int>(fg.width()) - 6; ++gx) {
                bool line_open = true;
                for (int dx = -2; dx <= 5; ++dx) {
                    if (fg.is_rock_cell(gx + dx, gy)) {
                        line_open = false;
                        break;
                    }
                }
                if (line_open && fg.is_rock_cell(gx, gy + 1) &&
                    !fg.is_rock_cell(gx + 2, gy + 2) && !fg.is_rock_cell(gx - 1, gy + 1)) {
                    base_gx = gx;
                    base_gy = gy;
                    break;
                }
            }
            if (base_gx >= 0) break;
        }
        CC_CHECK(base_gx >= 0);
        if (base_gx >= 0) {
            cc::BodyBlueprint bp_eye{};
            bp_eye.count = 2;
            bp_eye.segments[0] = mk_core();
            bp_eye.segments[1] = mk_seg(0, cc::OrganType::Eye, 1.0f, 0.0f);

            cc::BodyBlueprint bp_tgt{};
            bp_tgt.count = 1;
            bp_tgt.segments[0] = mk_core();

            const float obs_x = (static_cast<float>(base_gx) - 1.5f) * fg.cell_width();
            const float obs_y = (static_cast<float>(base_gy) + 0.5f) * fg.cell_height();
            const float tgt_x = (static_cast<float>(base_gx) + 2.5f) * fg.cell_width();
            const float tgt_y = (static_cast<float>(base_gy) + 2.5f) * fg.cell_height();

            const auto h_obs = sim.spawn_entity(make_manual_desc(bp_eye, obs_x, obs_y, 0.0f));
            auto d_tgt = make_manual_desc(bp_tgt, tgt_x, tgt_y);
            d_tgt.traits.base_r = 1.0f; d_tgt.traits.base_g = 0.0f; d_tgt.traits.base_b = 0.0f;
            (void)sim.spawn_entity(d_tgt);

            sim.step();
            const cc::VisionReading vr = sim.entities().vision[sim.entities().resolve_dense(h_obs)].primary;
            CC_CHECK(vr.target_class != cc::VisionTargetClass::Creature);
        }
    }

    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.eye_vision_range = 100.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_eye{};
        bp_eye.count = 2;
        bp_eye.segments[0] = mk_core();
        bp_eye.segments[1] = mk_seg(0, cc::OrganType::Eye, 1.0f, 0.0f);

        const auto h_obs = sim.spawn_entity(make_manual_desc(bp_eye, 200.0f, 200.0f, 0.0f));
        (void)sim.fields_mut().deposit_detritus(248.0f, 200.0f, 2.5f);

        sim.step();
        const cc::VisionReading vf = sim.entities().vision[sim.entities().resolve_dense(h_obs)].primary;
        CC_CHECK(vf.target_class == cc::VisionTargetClass::Food);
        CC_CHECK(vf.distance < 0.7f);
    }

    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.eye_vision_range = 100.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_eye{};
        bp_eye.count = 2;
        bp_eye.segments[0] = mk_core();
        bp_eye.segments[1] = mk_seg(0, cc::OrganType::Eye, 1.0f, 0.0f);

        const auto h_obs = sim.spawn_entity(make_manual_desc(bp_eye, 500.0f, 128.0f, 0.0f));
        cc::BodyBlueprint bp_t{};
        bp_t.count = 1;
        bp_t.segments[0] = mk_core();
        auto dt = make_manual_desc(bp_t, 20.0f, 128.0f);
        dt.traits.base_r = 1.0f; dt.traits.base_g = 0.0f; dt.traits.base_b = 0.0f;
        const auto h_tgt = sim.spawn_entity(dt);

        cc::BodyBlueprint bp_para{};
        bp_para.count = 2;
        bp_para.segments[0] = mk_core(4.5f, 3.0f);
        bp_para.segments[1] = mk_seg(0, cc::OrganType::Grip, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);
        cc::BodyBlueprint bp_host{};
        bp_host.count = 2;
        bp_host.segments[0] = mk_core(4.5f, 3.0f);
        bp_host.segments[1] = mk_seg(0, cc::OrganType::Fat, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f);

        auto dp = make_manual_desc(bp_para, 508.0f, 320.0f, 0.0f);
        dp.initial_energy_ratio = 0.25f;
        auto dh = make_manual_desc(bp_host, 4.0f, 320.0f, 0.0f);
        dh.vx = 18.0f;
        dh.initial_energy_ratio = 0.90f;
        const auto h_p = sim.spawn_entity(dp);
        const auto h_h = sim.spawn_entity(dh);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h_p)].latch = 1.0f;

        sim.step_n(15);

        const cc::VisionReading v_seam = pool.vision[pool.resolve_dense(h_obs)].primary;
        CC_CHECK(v_seam.target_class == cc::VisionTargetClass::Creature);
        CC_CHECK_EQ(v_seam.target_dense, pool.resolve_dense(h_tgt));
        CC_CHECK(pool.latch_type[pool.resolve_dense(h_p)] == cc::LatchType::Host);
        const cc::Vec2 seam_delta = cc::shortest_delta_vec(
            {pool.x[pool.resolve_dense(h_p)], pool.y[pool.resolve_dense(h_p)]},
            {pool.x[pool.resolve_dense(h_h)], pool.y[pool.resolve_dense(h_h)]},
            cfg.world_width, cfg.world_height, cfg.topology
        );
        CC_CHECK(seam_delta.length() < 22.0f);
    }
}

// 14. Multi-segment rock collision (rotation, narrow corridor) & interior procedural rock Grip anchoring.
void test_multicell_rock_corridor_rotation_and_interior_grip() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.rock_threshold = 0.52f;
    cfg.current_strength = 26.0f;
    cfg.flow_drag = 1.2f;
    cc::Simulation sim(cfg);

    const auto& fg = sim.fields();

    int adj_gx = -1, adj_gy = -1;
    for (int gy = 2; gy < static_cast<int>(fg.height()) - 2; ++gy) {
        for (int gx = 2; gx < static_cast<int>(fg.width()) - 2; ++gx) {
            if (!fg.is_rock_cell(gx, gy) && !fg.is_rock_cell(gx - 1, gy) &&
                !fg.is_rock_cell(gx, gy - 1) && !fg.is_rock_cell(gx, gy + 1) &&
                fg.is_rock_cell(gx + 1, gy)) {
                adj_gx = gx;
                adj_gy = gy;
                break;
            }
        }
        if (adj_gx >= 0) break;
    }
    CC_CHECK(adj_gx >= 0);

    if (adj_gx >= 0) {
        cc::BodyBlueprint bp_bar{};
        bp_bar.count = 4;
        bp_bar.segments[0] = mk_core(4.5f, 3.0f);
        bp_bar.segments[1] = mk_seg(0, cc::OrganType::Fat, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);
        bp_bar.segments[2] = mk_seg(1, cc::OrganType::Fat, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);
        bp_bar.segments[3] = mk_seg(0, cc::OrganType::Muscle, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f);

        const float px = (static_cast<float>(adj_gx) + 0.55f) * fg.cell_width();
        const float py = (static_cast<float>(adj_gy) + 0.50f) * fg.cell_height();
        auto d_spin = make_manual_desc(bp_bar, px, py, cc::kPi * 0.5f, 0);
        d_spin.omega_yaw = -6.0f;
        const auto h_spin = sim.spawn_entity(d_spin);

        cc::BodyBlueprint bp_anchor{};
        bp_anchor.count = 2;
        bp_anchor.segments[0] = mk_core(4.5f, 3.0f);
        bp_anchor.segments[1] = mk_seg(0, cc::OrganType::Grip, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);

        int grip_gx = adj_gx, grip_gy = adj_gy;
        float best_flow = -1.0f;
        for (int gy = 2; gy < static_cast<int>(fg.height()) - 2; ++gy) {
            for (int gx = 2; gx < static_cast<int>(fg.width()) - 2; ++gx) {
                if (gx == adj_gx && gy == adj_gy) continue;
                if (!fg.is_rock_cell(gx, gy) && fg.is_rock_cell(gx + 1, gy)) {
                    const float wx = (static_cast<float>(gx) + 0.5f) * fg.cell_width();
                    const float wy = (static_cast<float>(gy) + 0.5f) * fg.cell_height();
                    const float fspd = fg.sample_flow(wx, wy).length();
                    if (fspd > best_flow) {
                        best_flow = fspd;
                        grip_gx = gx;
                        grip_gy = gy;
                    }
                }
            }
        }
        const float ax = (static_cast<float>(grip_gx) + 0.45f) * fg.cell_width();
        const float ay = (static_cast<float>(grip_gy) + 0.50f) * fg.cell_height();
        auto d_anc = make_manual_desc(bp_anchor, ax, ay, 0.0f, 0);
        d_anc.vy = 22.0f;
        const auto h_anc = sim.spawn_entity(d_anc);
        sim.entities_mut().actuators[sim.entities().resolve_dense(h_anc)].latch = 1.0f;

        for (int step = 0; step < 30; ++step) {
            const uint32_t is_pre = sim.entities().resolve_dense(h_spin);
            sim.entities_mut().actuators[is_pre].turn = -1.0f;
            sim.entities_mut().vx[is_pre] = 35.0f;
            sim.step();

            const uint32_t is = sim.entities().resolve_dense(h_spin);
            const auto& b = sim.entities().body[is];
            const auto& bp = sim.entities().blueprint[is];
            const float ca = std::cos(sim.entities().yaw[is]);
            const float sa = std::sin(sim.entities().yaw[is]);
            for (uint32_t k = 0; k < bp.count; ++k) {
                if (!b.is_segment_grown(k)) continue;
                const cc::Vec2 off = cc::local_to_world_offset(seg_lx(b, k), seg_ly(b, k), ca, sa);
                CC_CHECK(!sim.fields().is_rock_at(sim.entities().x[is] + off.x, sim.entities().y[is] + off.y));
            }
        }

        const uint32_t ia = sim.entities().resolve_dense(h_anc);
        CC_CHECK(sim.entities().latch_type[ia] == cc::LatchType::Rock);
        CC_CHECK(std::hypot(sim.entities().x[ia] - ax, sim.entities().y[ia] - ay) < 12.0f);
    }

    bool ran_corridor = false;
    for (uint64_t s = 1; s <= 40 && !ran_corridor; ++s) {
        cc::WorldConfig ccfg = make_open_calm_config();
        ccfg.seed = 7000ULL + s;
        ccfg.rock_threshold = 0.48f;
        cc::Simulation csim(ccfg);
        const auto& cfg_grid = csim.fields();

        for (int gy = 2; gy < static_cast<int>(cfg_grid.height()) - 2 && !ran_corridor; ++gy) {
            for (int gx = 2; gx < static_cast<int>(cfg_grid.width()) - 2 && !ran_corridor; ++gx) {
                if (!cfg_grid.is_rock_cell(gx, gy) && !cfg_grid.is_rock_cell(gx - 1, gy) &&
                    !cfg_grid.is_rock_cell(gx - 1, gy - 1) && !cfg_grid.is_rock_cell(gx - 1, gy + 1) &&
                    cfg_grid.is_rock_cell(gx, gy - 1) && cfg_grid.is_rock_cell(gx, gy + 1)) {
                    ran_corridor = true;
                    cc::BodyBlueprint bp_wide{};
                    bp_wide.bilateral_symmetry = true;
                    bp_wide.count = 3;
                    bp_wide.segments[0] = mk_core(4.5f, 3.0f);
                    bp_wide.segments[1] = mk_seg(0, cc::OrganType::Fat, 0.5f, cc::kPi * 0.5f, 0.0f, 6.0f, 3.0f);
                    bp_wide.segments[2] = mk_seg(1, cc::OrganType::Fat, 1.0f, 0.0f, 0.0f, 6.0f, 3.0f);

                    const float sx = (static_cast<float>(gx) - 0.6f) * cfg_grid.cell_width();
                    const float sy = (static_cast<float>(gy) + 0.5f) * cfg_grid.cell_height();
                    auto dw = make_manual_desc(bp_wide, sx, sy, 0.0f, 0);
                    dw.vx = 40.0f;
                    const auto hw = csim.spawn_entity(dw);

                    for (int step = 0; step < 25; ++step) {
                        csim.entities_mut().vx[csim.entities().resolve_dense(hw)] = 40.0f;
                        csim.step();
                        const uint32_t iw = csim.entities().resolve_dense(hw);
                        const auto& b = csim.entities().body[iw];
                        const auto& bp = csim.entities().blueprint[iw];
                        const float ca = std::cos(csim.entities().yaw[iw]);
                        const float sa = std::sin(csim.entities().yaw[iw]);
                        for (uint32_t k = 0; k < bp.count; ++k) {
                            if (!b.is_segment_grown(k)) continue;
                            const cc::Vec2 off = cc::local_to_world_offset(seg_lx(b, k), seg_ly(b, k), ca, sa);
                            CC_CHECK(!csim.fields().is_rock_at(csim.entities().x[iw] + off.x, csim.entities().y[iw] + off.y));
                        }
                    }
                }
            }
        }
    }
    CC_CHECK(ran_corridor);
}

// 15. PendingDeath post-mortem guard & same-tick Dormancy flag consistency.
void test_pending_death_no_postmortem_actions_and_dormancy_consistency() {
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cfg.temp_penalty_rate = 0.0f;
        cfg.graze_rate = 0.0f;
        cfg.spike_base_damage = 50.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_para{};
        bp_para.count = 3;
        bp_para.segments[0] = mk_core(4.5f, 3.0f);
        bp_para.segments[1] = mk_seg(0, cc::OrganType::Grip, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);
        bp_para.segments[2] = mk_seg(0, cc::OrganType::SporeSac, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f);

        cc::BodyBlueprint bp_host{};
        bp_host.count = 1;
        bp_host.segments[0] = mk_core(4.5f, 3.0f);

        cc::BodyBlueprint bp_killer{};
        bp_killer.count = 2;
        bp_killer.segments[0] = mk_core(4.5f, 3.0f);
        bp_killer.segments[1] = mk_seg(0, cc::OrganType::Spike, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);

        auto dp = make_manual_desc(bp_para, 200.0f, 200.0f, 0.0f, 0);
        dp.initial_energy_ratio = 0.95f;
        dp.traits.spore_energy_ratio = 0.50f;
        auto dh = make_manual_desc(bp_host, 208.0f, 200.0f, 0.0f, 0);
        dh.initial_energy_ratio = 0.90f;

        const auto hp = sim.spawn_entity(dp);
        const auto hh = sim.spawn_entity(dh);
        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(hp)].latch = 1.0f;

        sim.step();
        CC_CHECK(pool.latch_type[pool.resolve_dense(hp)] == cc::LatchType::Host);

        const uint32_t ip0 = pool.resolve_dense(hp);
        const float core_wx = pool.x[ip0] + seg_lx(pool.body[ip0], 0);
        const float core_wy = pool.y[ip0] + seg_ly(pool.body[ip0], 0);
        auto dk = make_manual_desc(bp_killer, core_wx, core_wy - 6.0f, cc::kPi * 0.5f, 0);
        dk.vy = 60.0f;
        (void)sim.spawn_entity(dk);

        pool.actuators[pool.resolve_dense(hp)].want_spore = true;
        const float host_e_before = pool.energy[pool.resolve_dense(hh)];
        const double matter_before = sim.compute_stats().total_matter;

        sim.step();

        CC_CHECK(!pool.is_alive(hp));
        CC_CHECK_EQ(sim.compute_stats().total_spores_launched, 0ULL);
        CC_CHECK_NEAR(pool.energy[pool.resolve_dense(hh)], host_e_before, 1e-4f);
        const double matter_after = sim.compute_stats().total_matter;
        CC_CHECK(std::abs(matter_after - matter_before) / matter_before < 1e-4);
    }

    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cfg.temp_penalty_rate = 0.0f;
        cfg.graze_rate = 0.0f;
        cfg.enable_ecology = true;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_gland{};
        bp_gland.count = 3;
        bp_gland.segments[0] = mk_core(4.5f, 3.0f);
        bp_gland.segments[1] = mk_seg(0, cc::OrganType::Grip, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);
        bp_gland.segments[2] = mk_seg(0, cc::OrganType::PheromoneGland, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f, 0);

        cc::BodyBlueprint bp_host{};
        bp_host.count = 1;
        bp_host.segments[0] = mk_core(4.5f, 3.0f);

        const auto hg = sim.spawn_entity(make_manual_desc(bp_gland, 200.0f, 200.0f, 0.0f, 0));
        auto dh = make_manual_desc(bp_host, 208.0f, 200.0f, 0.0f, 0);
        dh.initial_energy_ratio = 0.90f;
        const auto hh = sim.spawn_entity(dh);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(hg)].latch = 1.0f;
        sim.step();
        CC_CHECK(pool.latch_type[pool.resolve_dense(hg)] == cc::LatchType::Host);

        const uint32_t ig = pool.resolve_dense(hg);
        pool.actuators[ig].want_dormant = true;
        pool.actuators[ig].pheromone_emit[0] = 1.0f;
        const float host_e_before = pool.energy[pool.resolve_dense(hh)];

        sim.step();

        CC_CHECK((pool.flags[pool.resolve_dense(hg)] & cc::kEntityFlagDormant) != 0U);
        CC_CHECK(pool.latch_type[pool.resolve_dense(hg)] == cc::LatchType::None);
        CC_CHECK_NEAR(pool.energy[pool.resolve_dense(hh)], host_e_before, 1e-4f);
        CC_CHECK_NEAR(sim.fields().sample_pheromone(0, 196.0f, 200.0f), 0.0f, 1e-5f);

        cc::WorldConfig cfg_no_eco = make_open_calm_config();
        cfg_no_eco.enable_ecology = false;
        cc::Simulation sim_no_eco(cfg_no_eco);
        const auto hne = sim_no_eco.spawn_entity(make_manual_desc(bp_host, 100.0f, 100.0f, 0.0f, 0));
        sim_no_eco.entities_mut().actuators[sim_no_eco.entities().resolve_dense(hne)].want_dormant = true;
        sim_no_eco.step();
        CC_CHECK((sim_no_eco.entities().flags[sim_no_eco.entities().resolve_dense(hne)] & cc::kEntityFlagDormant) != 0U);
    }
}

// 16. Max-segment pileup stability, latch chain + mid-tick host severing, bounded growth guard & legacy regen.
void test_high_density_32cell_pileup_latch_chains_and_edge_guards() {
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.rock_threshold = 0.65f;
        cfg.max_entities = 256;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 1;

        cc::BodyBlueprint bp_big{};
        bp_big.bilateral_symmetry = false;
        uint8_t n = 0;
        bp_big.segments[n++] = mk_core(4.5f, 2.6f);
        for (int ring = 0; ring < 20 && n < cc::kMaxBodySegments; ++ring) {
            const float ang = static_cast<float>(ring % 8) * (cc::kTwoPi / 8.0f);
            const int8_t parent = (ring < 8) ? static_cast<int8_t>(0) : static_cast<int8_t>(1 + (ring % 8));
            const cc::OrganType ct = (n % 5 == 0) ? cc::OrganType::Spike
                : (n % 5 == 1) ? cc::OrganType::Armor
                : (n % 5 == 2) ? cc::OrganType::Muscle
                : cc::OrganType::Fat;
            bp_big.segments[n++] = mk_seg(parent, ct, (ring < 8) ? 0.5f : 1.0f, (ring < 8) ? ang : 0.0f, 0.0f, 4.0f, 2.2f);
        }
        bp_big.count = n;
        bp_big = cc::sanitize_blueprint(bp_big);
        CC_CHECK(bp_big.count >= 19U);

        auto run_pileup = [&](uint32_t threads) {
            cc::WorldConfig c = cfg;
            c.num_threads = threads;
            cc::Simulation sim(c);

            float cx = 256.0f, cy = 256.0f;
            for (int gy = 4; gy < 28; ++gy) {
                for (int gx = 4; gx < 28; ++gx) {
                    if (!sim.fields().is_rock_cell(gx, gy) && !sim.fields().is_rock_cell(gx + 1, gy) &&
                        !sim.fields().is_rock_cell(gx - 1, gy) && !sim.fields().is_rock_cell(gx, gy + 1) &&
                        !sim.fields().is_rock_cell(gx, gy - 1)) {
                        cx = (static_cast<float>(gx) + 0.5f) * sim.fields().cell_width();
                        cy = (static_cast<float>(gy) + 0.5f) * sim.fields().cell_height();
                        break;
                    }
                }
            }

            for (int k = 0; k < 16; ++k) {
                const float ang = static_cast<float>(k) * (cc::kTwoPi / 16.0f);
                const float ox = cx + std::cos(ang) * 4.0f;
                const float oy = cy + std::sin(ang) * 4.0f;
                auto d = make_manual_desc(bp_big, ox, oy, ang, 0);
                d.vx = -std::cos(ang) * 20.0f;
                d.vy = -std::sin(ang) * 20.0f;
                d.initial_energy_ratio = 0.8f;
                (void)sim.spawn_entity(d);
            }

            const double m0 = sim.compute_stats().total_matter;
            sim.step_n(60);
            const double m1 = sim.compute_stats().total_matter;
            CC_CHECK(std::abs(m1 - m0) / m0 < 1e-4);

            const auto& pool = sim.entities();
            for (uint32_t i = 0; i < pool.count(); ++i) {
                CC_CHECK(std::isfinite(pool.x[i]) && std::isfinite(pool.y[i]));
                CC_CHECK(std::isfinite(pool.vx[i]) && std::isfinite(pool.vy[i]));
                CC_CHECK(std::isfinite(pool.omega_yaw[i]));
                CC_CHECK(!sim.fields().is_rock_at(pool.x[i], pool.y[i]));
                CC_CHECK(std::hypot(pool.vx[i], pool.vy[i]) <= cfg.max_speed + 1e-2f);
            }
            return sim.compute_state_hash();
        };

        const uint64_t h1 = run_pileup(1);
        const uint64_t h4 = run_pileup(4);
        CC_CHECK_EQ(h1, h4);
    }

    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.topology = cc::Topology::Bounded;
        cfg.initial_dissolved_nutrient = 3.0f;
        cfg.cell_growth_energy_cost = 2.0f;
        cfg.spore_launch_energy = 4.0f;
        cfg.basal_energy_burn = 0.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_grow{};
        bp_grow.count = 2;
        bp_grow.segments[0] = mk_core(4.5f, 3.0f);
        bp_grow.segments[1] = mk_seg(0, cc::OrganType::Fat, 0.0f, cc::kPi, 0.0f, 6.0f, 3.0f);
        auto dg = make_manual_desc(bp_grow, 4.0f, 150.0f, 0.0f, 1U);
        dg.initial_energy_ratio = 0.95f;
        dg.traits.growth_energy_ratio = 0.30f;
        const auto hg = sim.spawn_entity(dg);

        cc::BodyBlueprint bp_sp{};
        bp_sp.count = 2;
        bp_sp.segments[0] = mk_core(4.5f, 3.0f);
        bp_sp.segments[1] = mk_seg(0, cc::OrganType::SporeSac, 0.0f, cc::kPi, 0.0f, 4.5f, 3.0f);
        auto ds = make_manual_desc(bp_sp, 10.0f, 300.0f, 0.0f, 0);
        ds.initial_energy_ratio = 0.95f;
        ds.traits.spore_energy_ratio = 0.30f;
        const auto hs = sim.spawn_entity(ds);
        sim.entities_mut().actuators[sim.entities().resolve_dense(hs)].want_spore = true;

        sim.step_n(10);

        CC_CHECK_EQ(sim.entities().body[sim.entities().resolve_dense(hg)].grown_count, 1U);
        CC_CHECK_EQ(sim.compute_stats().total_spores_launched, 0ULL);
    }

    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cfg.temp_penalty_rate = 0.0f;
        cfg.graze_rate = 0.0f;
        cc::Simulation sim(cfg);

        cc::EntitySpawnDesc legacy{};
        legacy.x = 256.0f;
        legacy.y = 256.0f;
        legacy.use_blueprint = false;
        legacy.max_hp = 10.0f;
        legacy.hp = 10.0f;
        legacy.max_energy = 30.0f;
        legacy.energy = 25.0f;
        legacy.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        const auto hl = sim.spawn_entity(legacy);

        sim.step_n(20);
        const uint32_t il = sim.entities().resolve_dense(hl);
        CC_CHECK_NEAR(sim.entities().energy[il], 25.0f, 1e-4f);
        CC_CHECK_NEAR(sim.entities().body[il].segment_hp[0], 10.0f, 1e-4f);
    }

    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cfg.graze_rate = 0.0f;
        cfg.cell_regen_rate = 0.0f;
        cfg.spike_base_damage = 35.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_a{};
        bp_a.count = 2;
        bp_a.segments[0] = mk_core(4.5f, 3.0f);
        bp_a.segments[1] = mk_seg(0, cc::OrganType::Grip, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);

        cc::BodyBlueprint bp_b{};
        bp_b.count = 3;
        bp_b.segments[0] = mk_core(4.5f, 3.0f);
        bp_b.segments[1] = mk_seg(0, cc::OrganType::Eye, 0.0f, cc::kPi, 0.0f, 4.5f, 2.5f);
        bp_b.segments[2] = mk_seg(0, cc::OrganType::Grip, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);

        cc::BodyBlueprint bp_c{};
        bp_c.count = 1;
        bp_c.segments[0] = mk_core(4.5f, 3.0f);

        const auto ha = sim.spawn_entity(make_manual_desc(bp_a, 180.0f, 200.0f, 0.0f, 0));
        const auto hb = sim.spawn_entity(make_manual_desc(bp_b, 200.0f, 200.0f, 0.0f, 0));
        const auto hc = sim.spawn_entity(make_manual_desc(bp_c, 214.0f, 200.0f, 0.0f, 0));

        auto& pool = sim.entities_mut();
        const uint32_t ia0 = pool.resolve_dense(ha);
        const uint32_t ib0 = pool.resolve_dense(hb);
        const uint32_t ic0 = pool.resolve_dense(hc);
        pool.x[ia0] = (pool.x[ib0] + seg_lx(pool.body[ib0], 1)) - 4.5f - seg_lx(pool.body[ia0], 1);
        pool.x[ic0] = (pool.x[ib0] + seg_lx(pool.body[ib0], 2)) + 4.5f;
        pool.actuators[ia0].latch = 1.0f;
        pool.actuators[ib0].latch = 1.0f;

        sim.step();
        CC_CHECK(pool.latch_type[pool.resolve_dense(ha)] == cc::LatchType::Host);
        CC_CHECK(pool.latch_type[pool.resolve_dense(hb)] == cc::LatchType::Host);

        cc::BodyBlueprint bp_ram{};
        bp_ram.count = 2;
        bp_ram.segments[0] = mk_core(4.5f, 3.0f);
        bp_ram.segments[1] = mk_seg(0, cc::OrganType::Spike, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);

        const uint32_t ib1 = pool.resolve_dense(hb);
        const float beye_x = pool.x[ib1] + seg_lx(pool.body[ib1], 1);
        const float beye_y = pool.y[ib1] + seg_ly(pool.body[ib1], 1);
        auto dram = make_manual_desc(bp_ram, beye_x, beye_y - 6.0f, cc::kPi * 0.5f, 0);
        dram.vy = 50.0f;
        (void)sim.spawn_entity(dram);
        pool.energy[pool.resolve_dense(hc)] = 0.0f;

        const double m0 = sim.compute_stats().total_matter;
        sim.step_n(3);
        const double m1 = sim.compute_stats().total_matter;

        CC_CHECK(!pool.is_alive(hc));
        CC_CHECK(pool.is_alive(ha) && pool.is_alive(hb));
        CC_CHECK(pool.latch_type[pool.resolve_dense(ha)] == cc::LatchType::None);
        CC_CHECK(pool.latch_type[pool.resolve_dense(hb)] == cc::LatchType::None);
        CC_CHECK(std::abs(m1 - m0) / m0 < 1e-4);
    }

    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cfg.graze_rate = 0.0f;
        cfg.cell_regen_rate = 0.0f;
        cfg.spike_base_damage = 10.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_disk{};
        uint8_t n = 0;
        bp_disk.segments[n++] = mk_core(4.5f, 3.0f);
        for (int ring = 0; ring < 18 && n < cc::kMaxBodySegments; ++ring) {
            const float ang = static_cast<float>(ring % 6) * (cc::kTwoPi / 6.0f);
            const int8_t parent = (ring < 6) ? static_cast<int8_t>(0) : static_cast<int8_t>(1 + (ring % 6));
            bp_disk.segments[n++] = mk_seg(parent, cc::OrganType::Fat, (ring < 6) ? 0.5f : 1.0f, (ring < 6) ? ang : 0.0f, 0.0f, 4.5f, 3.0f);
        }
        bp_disk.count = n;
        bp_disk = cc::sanitize_blueprint(bp_disk);

        const auto h0 = sim.spawn_entity(make_manual_desc(bp_disk, 256.0f, 256.0f, 0.0f, 0));
        const auto h1 = sim.spawn_entity(make_manual_desc(bp_disk, 259.0f, 256.0f, 0.0f, 0));

        cc::BodyBlueprint bp_spk{};
        bp_spk.count = 2;
        bp_spk.segments[0] = mk_core(4.5f, 3.0f);
        bp_spk.segments[1] = mk_seg(0, cc::OrganType::Spike, 1.0f, 0.0f, 0.0f, 4.5f, 3.0f);

        const uint32_t i0 = sim.entities().resolve_dense(h0);
        float min_lx = 0.0f;
        for (uint32_t k = 0; k < bp_disk.count; ++k) {
            min_lx = std::min(min_lx, seg_lx(sim.entities().body[i0], k));
        }
        auto d2 = make_manual_desc(bp_spk, 256.0f + min_lx - 11.0f, 256.0f, 0.0f, 0);
        d2.vx = 40.0f;
        const auto h2 = sim.spawn_entity(d2);
        const uint32_t i2 = sim.entities().resolve_dense(h2);
        sim.entities_mut().x[i2] = (256.0f + min_lx) - (6.0f - 1.2f) - seg_lx(sim.entities().body[i2], 1);
        sim.entities_mut().z[i2] = sim.entities().z[i0];

        const float hp0_before = sim.entities().hp[i0];
        const float x0_before = sim.entities().x[i0];
        const float x1_before = sim.entities().x[sim.entities().resolve_dense(h1)];

        sim.step();

        const uint32_t i0_after = sim.entities().resolve_dense(h0);
        const uint32_t i1_after = sim.entities().resolve_dense(h1);
        CC_CHECK(sim.entities().hp[i0_after] < hp0_before - 1.0f);
        CC_CHECK(std::abs(sim.entities().x[i0_after] - x0_before) < 3.0f);
        CC_CHECK(std::abs(sim.entities().x[i1_after] - x1_before) < 3.0f);
    }
}

// 17. 3D Articulated Legged Walking on Flat Terrain & Steep Cliff Resistance/Sliding vs Grip.
void test_3d_legged_walking_and_steep_cliff_mechanics() {
    // Part A: Flat dry terrain walking forward, idle, and reverse driven purely by CPG limb sweeps.
    float flat_dist_fwd = 0.0f;
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 4242ULL;
        cfg.num_threads = 2;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f; // Pure dry land
        cfg.terrain_height_scale = 2.0f; // Nearly flat meadow
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cfg.dt = 1.0f / 60.0f;
        cc::Simulation sim(cfg);

        auto spawn_quad = [&](float x, float y) {
            auto d = make_manual_desc(cc::make_quadruped_grazer_blueprint(), x, y, 0.0f, 0);
            d.traits = cc::make_quadruped_grazer_traits();
            d.initial_energy_ratio = 0.9f;
            return sim.spawn_entity(d);
        };

        const auto h_fwd = spawn_quad(120.0f, 160.0f);
        const auto h_idle = spawn_quad(120.0f, 260.0f);
        const auto h_rev = spawn_quad(360.0f, 360.0f);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h_fwd)].gait_drive = 1.0f;
        pool.actuators[pool.resolve_dense(h_idle)].gait_drive = 0.0f;
        pool.actuators[pool.resolve_dense(h_rev)].gait_drive = -1.0f;

        sim.step_n(120);

        const uint32_t ifwd = pool.resolve_dense(h_fwd);
        const uint32_t iidle = pool.resolve_dense(h_idle);
        const uint32_t irev = pool.resolve_dense(h_rev);

        flat_dist_fwd = pool.x[ifwd] - 120.0f;
        const float idle_move = std::hypot(pool.x[iidle] - 120.0f, pool.y[iidle] - 260.0f);
        const float rev_dx = pool.x[irev] - 360.0f;

        CC_CHECK(flat_dist_fwd > 18.0f);
        CC_CHECK(idle_move < 1.5f);
        CC_CHECK(rev_dx < -10.0f);
        CC_CHECK(pool.limb_contact_frac[ifwd] > 0.0f);
        CC_CHECK(pool.z[ifwd] >= sim.fields().sample_height(pool.x[ifwd], pool.y[ifwd]));
    }

    // Part B: Steep sculpted cliff slows/slides non-Grip quadruped while Grip-tipped scavenger resists sliding.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 4242ULL;
        cfg.num_threads = 2;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 160.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f; // No legacy rock wall — pure steep heightfield cliff!
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cfg.dt = 1.0f / 60.0f;
        cc::Simulation sim(cfg);

        // Sculpt a steep mountain plateau on the +X side to create a clean steep ramp facing -X.
        CC_CHECK(sim.apply_terrain_sculpt_brush(320.0f, 256.0f, 96.0f, 120.0f) > 0U);

        // Find a steep ramp point (slope > 0.55) where normal points toward -X (uphill is +X).
        float cliff_x = 240.0f;
        float cliff_y = 256.0f;
        float best_score = -1.0f;
        for (float x = 210.0f; x <= 290.0f; x += 4.0f) {
            const float sl = sim.fields().sample_slope(x, 256.0f);
            const cc::Vec3 n = sim.fields().sample_normal(x, 256.0f);
            if (sl > 0.55f && n.x < -0.45f && sl > best_score) {
                best_score = sl;
                cliff_x = x;
                cliff_y = 256.0f;
            }
        }
        CC_CHECK(best_score > 0.55f);

        // Quadruped trying to walk uphill (+X) on the steep cliff slows/slides vs flat terrain.
        auto d_q_climb = make_manual_desc(cc::make_quadruped_grazer_blueprint(), cliff_x, cliff_y, 0.0f, 0);
        d_q_climb.traits = cc::make_quadruped_grazer_traits();
        d_q_climb.initial_energy_ratio = 0.9f;
        const auto h_q_climb = sim.spawn_entity(d_q_climb);

        // Idle quadruped vs idle Grip-equipped ArmoredScavenger on symmetric steep spots.
        auto d_q_slide = make_manual_desc(cc::make_quadruped_grazer_blueprint(), cliff_x, cliff_y - 16.0f, 0.0f, 0);
        d_q_slide.traits = cc::make_quadruped_grazer_traits();
        d_q_slide.initial_energy_ratio = 0.9f;
        const auto h_q_slide = sim.spawn_entity(d_q_slide);

        auto d_grip = make_manual_desc(cc::make_armored_scavenger_blueprint(), cliff_x, cliff_y + 16.0f, 0.0f, 0);
        d_grip.traits = cc::make_armored_scavenger_traits();
        d_grip.initial_energy_ratio = 0.9f;
        const auto h_grip = sim.spawn_entity(d_grip);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h_q_climb)].gait_drive = 1.0f;
        pool.actuators[pool.resolve_dense(h_q_slide)].gait_drive = 0.0f;
        pool.actuators[pool.resolve_dense(h_grip)].gait_drive = 0.0f;
        pool.actuators[pool.resolve_dense(h_grip)].latch = 1.0f;

        sim.step_n(90);

        const float climb_dx = pool.x[pool.resolve_dense(h_q_climb)] - cliff_x;
        const float quad_slide_dx = pool.x[pool.resolve_dense(h_q_slide)] - cliff_x;
        const float grip_slide_dx = pool.x[pool.resolve_dense(h_grip)] - cliff_x;

        CC_CHECK(climb_dx < flat_dist_fwd * 0.50f); // Steep cliff strongly resists uphill climbing
        CC_CHECK(quad_slide_dx < -1.0f);            // Unanchored quadruped slides downhill (-X)
        CC_CHECK(std::abs(grip_slide_dx) < std::abs(quad_slide_dx) * 0.45f); // Grip holds fast on cliff
    }
}

// 18. 3D Finned Swimming Hydrodynamics & Damage-Coupled Asymmetric Limping.
void test_3d_finned_swimming_and_severed_limb_limping() {
    // Part A: Finned creatures physically swim forward underwater via CPG fin/tail sweeps,
    // and cannot swim through dry air.
    float swim_dist_water = 0.0f;
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Toroidal;
        cfg.seed = 31415ULL;
        cfg.num_threads = 2;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.98f;
        cfg.terrain_height_scale = 120.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.dt = 1.0f / 60.0f;
        cc::Simulation sim(cfg);

        auto d_swim = make_manual_desc(cc::make_aquatic_hunter_blueprint(), 120.0f, 200.0f, 0.0f, 0);
        d_swim.traits = cc::make_aquatic_hunter_traits();
        d_swim.z = sim.fields().sea_level_z() - 25.0f; // Mid-water, zero seabed contact
        d_swim.initial_energy_ratio = 0.9f;
        const auto h_swim = sim.spawn_entity(d_swim);

        auto d_idle = d_swim;
        d_idle.y = 320.0f;
        const auto h_idle = sim.spawn_entity(d_idle);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h_swim)].gait_drive = 1.0f;
        pool.actuators[pool.resolve_dense(h_idle)].gait_drive = 0.0f;

        sim.step_n(120);

        const uint32_t isw = pool.resolve_dense(h_swim);
        const uint32_t iid = pool.resolve_dense(h_idle);
        swim_dist_water = pool.x[isw] - 120.0f;
        CC_CHECK(swim_dist_water > 25.0f);
        CC_CHECK(std::abs(pool.x[iid] - 120.0f) < 1.0f);
        CC_CHECK_NEAR(pool.limb_contact_frac[isw], 0.0f, 1e-4f); // Pure hydrodynamic propulsion!
    }
    {
        // Stranded on dry land: fins cannot swim through air -> much less forward distance.
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 31415ULL;
        cfg.num_threads = 1;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 2.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.oxygen_drain_rate = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cfg.dt = 1.0f / 60.0f;
        cc::Simulation sim(cfg);

        auto d_land = make_manual_desc(cc::make_aquatic_hunter_blueprint(), 120.0f, 200.0f, 0.0f, 0);
        d_land.traits = cc::make_aquatic_hunter_traits();
        d_land.initial_energy_ratio = 0.9f;
        const auto h_land = sim.spawn_entity(d_land);
        sim.entities_mut().actuators[sim.entities().resolve_dense(h_land)].gait_drive = 1.0f;

        sim.step_n(120);
        const float land_dist = sim.entities().x[sim.entities().resolve_dense(h_land)] - 120.0f;
        CC_CHECK(land_dist < swim_dist_water * 0.45f);
    }

    // Part B: Severing legs on one side of a symmetric quadruped visibly alters trajectory & heading!
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 9999ULL;
        cfg.num_threads = 2;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 1.5f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.cell_growth_energy_cost = 10000.0f;
        cfg.desiccation_rate = 0.0f;
        cfg.dt = 1.0f / 60.0f;
        cc::Simulation sim(cfg);

        auto d_a = make_manual_desc(cc::make_quadruped_grazer_blueprint(), 120.0f, 180.0f, 0.0f, 0);
        d_a.traits = cc::make_quadruped_grazer_traits();
        d_a.initial_energy_ratio = 0.9f;
        auto d_b = d_a;
        d_b.y = 320.0f;

        const auto ha = sim.spawn_entity(d_a);
        const auto hb = sim.spawn_entity(d_b);

        auto& pool = sim.entities_mut();
        const uint32_t ia0 = pool.resolve_dense(ha);
        const uint32_t ib0 = pool.resolve_dense(hb);
        pool.actuators[ia0].gait_drive = 1.0f;
        pool.actuators[ib0].gait_drive = 1.0f;

        // Sever all right-side (-1) Muscle leg segments on Twin B.
        const auto& bp_b = pool.blueprint[ib0];
        auto& body_b = pool.body[ib0];
        uint32_t severed_cnt = 0;
        for (uint32_t k = 1; k < bp_b.count; ++k) {
            if (body_b.segment_side[k] < 0 && bp_b.segments[k].type == cc::OrganType::Muscle) {
                body_b.grown_mask &= ~(1U << k);
                body_b.segment_hp[k] = 0.0f;
                ++severed_cnt;
            }
        }
        CC_CHECK(severed_cnt >= 2U);
        float detached_bio = 0.0f;
        (void)cc::prune_disconnected_segments(body_b, bp_b, detached_bio);
        (void)cc::recompute_body_physics(body_b, bp_b, cfg.linear_drag);
        pool.sync_body_scalars(ib0);

        sim.step_n(150);

        const uint32_t ia = pool.resolve_dense(ha);
        const uint32_t ib = pool.resolve_dense(hb);

        const float lat_a = std::abs(pool.y[ia] - 180.0f);
        const float lat_b = std::abs(pool.y[ib] - 320.0f);
        const float yaw_diff = std::abs(cc::wrap_angle(pool.yaw[ib] - pool.yaw[ia]));

        CC_CHECK(pool.x[ia] - 120.0f > 20.0f);
        CC_CHECK(lat_a < 10.0f);
        CC_CHECK(yaw_diff > 0.20f || lat_b > lat_a + 6.0f);
    }
}

// 19. Gill vs Lung vs Amphibious Oxygen & Hot/Dry Biome Hydration Mechanics.
void test_3d_gill_lung_oxygen_and_hydration() {
    // Part A: Underwater oxygen (Gill thrives, Amphibian thrives, Lung drains).
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.sea_level = 0.98f;
        cfg.terrain_height_scale = 80.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.oxygen_drain_rate = 0.20f;
        cfg.dt = 1.0f / 30.0f;
        cc::Simulation sim(cfg);

        auto spawn_hab = [&](float x, float at) {
            cc::BodyBlueprint bp{};
            bp.count = 1;
            bp.segments[0] = mk_core();
            auto d = make_manual_desc(bp, x, 256.0f);
            d.z = sim.fields().sea_level_z() - 20.0f;
            d.traits.aquatic_terrestrial = at;
            d.oxygen = 0.85f;
            return sim.spawn_entity(d);
        };

        const auto h_gill = spawn_hab(140.0f, 0.05f);
        const auto h_amph = spawn_hab(240.0f, 0.50f);
        const auto h_lung = spawn_hab(340.0f, 0.95f);

        sim.step_n(90); // 3.0 seconds

        const auto& pool = sim.entities();
        CC_CHECK(pool.oxygen[pool.resolve_dense(h_gill)] > 0.95f);
        CC_CHECK(pool.oxygen[pool.resolve_dense(h_amph)] > 0.90f);
        CC_CHECK(pool.oxygen[pool.resolve_dense(h_lung)] < 0.45f);
    }

    // Part B: On dry land oxygen (Lung thrives, Amphibian thrives, Gill suffocates & loses Core HP).
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.sea_level = 0.0f; // Dry land
        cfg.terrain_height_scale = 4.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.cell_regen_rate = 0.0f;
        cfg.oxygen_drain_rate = 0.35f;
        cfg.desiccation_rate = 0.0f;
        cfg.dt = 1.0f / 30.0f;
        cc::Simulation sim(cfg);

        auto spawn_hab = [&](float x, float at) {
            cc::BodyBlueprint bp{};
            bp.count = 1;
            bp.segments[0] = mk_core();
            auto d = make_manual_desc(bp, x, 256.0f);
            d.traits.aquatic_terrestrial = at;
            d.oxygen = 0.70f;
            return sim.spawn_entity(d);
        };

        const auto h_gill = spawn_hab(140.0f, 0.05f);
        const auto h_amph = spawn_hab(240.0f, 0.50f);
        const auto h_lung = spawn_hab(340.0f, 0.95f);

        const float gill_hp0 = sim.entities().hp[sim.entities().resolve_dense(h_gill)];
        sim.step_n(120); // 4.0 seconds -> gill depletes O2 and takes hypoxia damage

        const auto& pool = sim.entities();
        CC_CHECK(pool.oxygen[pool.resolve_dense(h_lung)] > 0.95f);
        CC_CHECK(pool.oxygen[pool.resolve_dense(h_amph)] > 0.80f);
        CC_CHECK(pool.oxygen[pool.resolve_dense(h_gill)] < 0.05f);
        CC_CHECK(pool.hp[pool.resolve_dense(h_gill)] < gill_hp0 - 0.5f);
    }

    // Part C: Hot dry desert drains hydration faster on low-adaptation creatures than terrestrial specialists.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = cc::MapPreset::CanyonOasis;
        cfg.seed = 2026ULL;
        cfg.num_threads = 1;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.rock_threshold = 2.0f;
        cfg.base_temperature = 38.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.oxygen_drain_rate = 0.0f;
        cfg.desiccation_rate = 0.15f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.dt = 1.0f / 30.0f;
        cc::Simulation sim(cfg);

        // Locate a dry desert cell (above sea level with low moisture) and a wet underwater cell.
        float dry_x = 128.0f, dry_y = 64.0f, min_m = 2.0f;
        float wet_x = 256.0f, wet_y = 256.0f;
        bool found_wet = false;
        const auto& fg = sim.fields();
        for (uint32_t gy = 2; gy < fg.height() - 2; ++gy) {
            for (uint32_t gx = 2; gx < fg.width() - 2; ++gx) {
                const float wx = (static_cast<float>(gx) + 0.5f) * fg.cell_width();
                const float wy = (static_cast<float>(gy) + 0.5f) * fg.cell_height();
                if (fg.sample_water_depth(wx, wy) < -12.0f &&
                    fg.sample_slope(wx, wy) < 0.25f &&
                    fg.sample_biome(wx, wy) == cc::BiomeType::Desert) {
                    const float m = fg.sample_moisture(wx, wy);
                    if (m < min_m) {
                        min_m = m;
                        dry_x = wx;
                        dry_y = wy;
                    }
                } else if (!found_wet && fg.sample_water_depth(wx, wy) > 8.0f) {
                    wet_x = wx;
                    wet_y = wy;
                    found_wet = true;
                }
            }
        }
        CC_CHECK(min_m < 0.45f);

        cc::BodyBlueprint bp{};
        bp.count = 1;
        bp.segments[0] = mk_core();

        auto d_aq_dry = make_manual_desc(bp, dry_x, dry_y);
        d_aq_dry.traits.aquatic_terrestrial = 0.10f;
        d_aq_dry.hydration = 0.90f;

        auto d_terr_dry = make_manual_desc(bp, dry_x + 12.0f, dry_y);
        d_terr_dry.traits.aquatic_terrestrial = 0.95f;
        d_terr_dry.hydration = 0.90f;

        const auto h_aq_dry = sim.spawn_entity(d_aq_dry);
        const auto h_terr_dry = sim.spawn_entity(d_terr_dry);

        cc::EntityHandle h_wet = cc::kInvalidHandle;
        if (found_wet) {
            auto d_wet = make_manual_desc(bp, wet_x, wet_y);
            d_wet.z = fg.sea_level_z() - 4.0f;
            d_wet.traits.aquatic_terrestrial = 0.10f;
            d_wet.hydration = 0.60f;
            h_wet = sim.spawn_entity(d_wet);
        }

        sim.step_n(90);

        const auto& pool = sim.entities();
        const float hyd_aq = pool.hydration[pool.resolve_dense(h_aq_dry)];
        const float hyd_terr = pool.hydration[pool.resolve_dense(h_terr_dry)];
        CC_CHECK(hyd_aq < 0.72f);
        CC_CHECK(hyd_aq < hyd_terr - 0.10f);
        if (h_wet.is_valid()) {
            CC_CHECK(pool.hydration[pool.resolve_dense(h_wet)] > 0.85f);
        }
    }
}

// 20. 3D Z-Separation Narrowphase Filtering & 3D Eye Pitch + Heightfield Ridge LOS Occlusion.
void test_3d_z_separation_and_ridge_vision_occlusion() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Bounded;
    cfg.seed = 54321ULL;
    cfg.num_threads = 2;
    cfg.max_entities = 64;
    cfg.initial_entities = 0;
    cfg.sea_level = 0.95f;
    cfg.terrain_height_scale = 120.0f;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 2.0f; // No rock cells: pure 3D heightfield!
    cfg.current_strength = 0.0f;
    cfg.flow_drag = 0.0f;
    cfg.basal_energy_burn = 0.0f;
    cfg.eye_vision_range = 120.0f;
    cfg.eye_half_fov = 0.85f;
    cfg.dt = 1.0f / 60.0f;
    cc::Simulation sim(cfg);

    // Part A: Entities at identical (x, y) separated in Z do NOT collide!
    cc::BodyBlueprint bp_spk{};
    bp_spk.count = 2;
    bp_spk.segments[0] = mk_core(4.5f, 2.5f);
    bp_spk.segments[1] = mk_seg(0, cc::OrganType::Spike, 1.0f, 0.0f, 0.0f, 4.5f, 2.5f);

    const float base_h = sim.fields().sample_height(140.0f, 140.0f);
    auto d_low = make_manual_desc(bp_spk, 140.0f, 140.0f, 0.0f, 0);
    d_low.z = base_h + 15.0f;
    auto d_high = make_manual_desc(bp_spk, 140.0f, 140.0f, cc::kPi, 0);
    d_high.z = base_h + 45.0f; // 30 units above!

    const auto h_low = sim.spawn_entity(d_low);
    const auto h_high = sim.spawn_entity(d_high);
    const float hp_low0 = sim.entities().hp[sim.entities().resolve_dense(h_low)];

    // Part B: 3D Eye vertical pitch detection + heightfield ridge occlusion.
    cc::BodyBlueprint bp_eye{};
    bp_eye.count = 2;
    bp_eye.segments[0] = mk_core();
    bp_eye.segments[1] = mk_seg(0, cc::OrganType::Eye, 1.0f, 0.0f);

    cc::BodyBlueprint bp_tgt{};
    bp_tgt.count = 1;
    bp_tgt.segments[0] = mk_core();

    const float obs_base_h = sim.fields().sample_height(220.0f, 256.0f);
    auto d_obs = make_manual_desc(bp_eye, 220.0f, 256.0f, 0.0f, 0);
    d_obs.z = obs_base_h + 24.0f;
    auto d_tgt = make_manual_desc(bp_tgt, 280.0f, 256.0f, 0.0f, 0);
    d_tgt.z = obs_base_h + 44.0f; // 20 units higher -> positive pitch!
    d_tgt.traits.base_r = 1.0f;
    d_tgt.traits.base_g = 0.05f;
    d_tgt.traits.base_b = 0.05f;

    const auto h_obs = sim.spawn_entity(d_obs);
    (void)sim.spawn_entity(d_tgt);

    sim.step();

    const auto& pool = sim.entities();
    CC_CHECK_EQ(pool.touched_entity[pool.resolve_dense(h_low)], 0U);
    CC_CHECK_EQ(pool.touched_entity[pool.resolve_dense(h_high)], 0U);
    CC_CHECK_NEAR(pool.hp[pool.resolve_dense(h_low)], hp_low0, 1e-4f);

    const cc::VisionReading v_open = pool.vision[pool.resolve_dense(h_obs)].primary;
    CC_CHECK(v_open.target_class == cc::VisionTargetClass::Creature);
    CC_CHECK(v_open.rel_pitch > 0.20f);

    // Now sculpt a tall heightfield ridge directly between observer (x=220) and target (x=280)!
    CC_CHECK(sim.apply_terrain_sculpt_brush(250.0f, 256.0f, 26.0f, 110.0f) > 0U);
    sim.step();

    const cc::VisionReading v_blocked = sim.entities().vision[sim.entities().resolve_dense(h_obs)].primary;
    CC_CHECK(v_blocked.target_class != cc::VisionTargetClass::Creature);
}

// 21. All-Archetype 3D Steering Sign/Symmetry (Moving & In-Place Pivot), Hopping, and Hydrofoil Climb/Dive.
void test_3d_all_archetype_steering_hopping_and_hydrofoil_dive() {
    auto make_land_cfg = [](float dt = 1.0f / 60.0f) {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 1234ULL;
        cfg.num_threads = 2;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 0.05f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.oxygen_drain_rate = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cfg.dt = dt;
        return cfg;
    };

    auto make_arch_desc = [](uint32_t arch, float x, float y, float z) {
        cc::EntitySpawnDesc d{};
        d.x = x;
        d.y = y;
        d.z = z;
        d.yaw = 0.0f;
        d.use_blueprint = true;
        d.blueprint = cc::make_archetype_blueprint(arch);
        d.traits = cc::make_archetype_traits(arch);
        d.initial_grown_segments = 0U;
        d.initial_energy_ratio = 0.9f;
        d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        return d;
    };

    // Part A: All 4 legged archetypes walk straight at turn=0, turn LEFT (+yaw) at turn=+1,
    // turn RIGHT (-yaw) at turn=-1, AND pivot cleanly in place when drive=0!
    for (uint32_t arch : {3U, 5U, 6U, 7U}) {
        cc::Simulation s_straight(make_land_cfg());
        cc::Simulation s_left(make_land_cfg());
        cc::Simulation s_right(make_land_cfg());
        cc::Simulation s_pivot_l(make_land_cfg());
        cc::Simulation s_pivot_r(make_land_cfg());

        const auto h0 = s_straight.spawn_entity(make_arch_desc(arch, 150.0f, 256.0f, 0.0f));
        const auto hl = s_left.spawn_entity(make_arch_desc(arch, 150.0f, 256.0f, 0.0f));
        const auto hr = s_right.spawn_entity(make_arch_desc(arch, 150.0f, 256.0f, 0.0f));
        const auto hpl = s_pivot_l.spawn_entity(make_arch_desc(arch, 256.0f, 256.0f, 0.0f));
        const auto hpr = s_pivot_r.spawn_entity(make_arch_desc(arch, 256.0f, 256.0f, 0.0f));

        s_straight.entities_mut().actuators[s_straight.entities().resolve_dense(h0)].gait_drive = 1.0f;
        {
            auto& a = s_left.entities_mut().actuators[s_left.entities().resolve_dense(hl)];
            a.gait_drive = 1.0f;
            a.turn = 1.0f;
        }
        {
            auto& a = s_right.entities_mut().actuators[s_right.entities().resolve_dense(hr)];
            a.gait_drive = 1.0f;
            a.turn = -1.0f;
        }
        s_pivot_l.entities_mut().actuators[s_pivot_l.entities().resolve_dense(hpl)].turn = 1.0f;
        s_pivot_r.entities_mut().actuators[s_pivot_r.entities().resolve_dense(hpr)].turn = -1.0f;

        // 120 ticks crosses 2*pi gait phase to also guard against non-integer cpg_freq_mult wrap spikes!
        s_straight.step_n(120);
        s_left.step_n(120);
        s_right.step_n(120);
        s_pivot_l.step_n(90);
        s_pivot_r.step_n(90);

        const uint32_t i0 = s_straight.entities().resolve_dense(h0);
        CC_CHECK(s_straight.entities().x[i0] - 150.0f > 10.0f);
        CC_CHECK(std::abs(s_straight.entities().yaw[i0]) < 0.20f);
        CC_CHECK(s_left.entities().yaw[s_left.entities().resolve_dense(hl)] > 0.25f);
        CC_CHECK(s_right.entities().yaw[s_right.entities().resolve_dense(hr)] < -0.25f);
        CC_CHECK(s_pivot_l.entities().yaw[s_pivot_l.entities().resolve_dense(hpl)] > 0.20f);
        CC_CHECK(s_pivot_r.entities().yaw[s_pivot_r.entities().resolve_dense(hpr)] < -0.20f);
    }

    // Part B: Hopping / pouncing (gp_channel == 1, pitch_jump = +1.0) launches grounded land legs upward!
    for (uint32_t arch : {3U, 5U, 6U}) {
        cc::Simulation s0(make_land_cfg());
        cc::Simulation sj(make_land_cfg());
        const auto h0 = s0.spawn_entity(make_arch_desc(arch, 150.0f, 256.0f, 0.0f));
        const auto hj = sj.spawn_entity(make_arch_desc(arch, 150.0f, 256.0f, 0.0f));
        s0.step_n(20);
        sj.step_n(20);

        s0.entities_mut().actuators[s0.entities().resolve_dense(h0)].gait_drive = 1.0f;
        auto& aj = sj.entities_mut().actuators[sj.entities().resolve_dense(hj)];
        aj.gait_drive = 1.0f;
        aj.pitch_jump = 1.0f;

        float max_vz0 = 0.0f;
        float max_vzj = 0.0f;
        for (int t = 0; t < 60; ++t) {
            s0.step();
            sj.step();
            max_vz0 = std::max(max_vz0, s0.entities().vz[s0.entities().resolve_dense(h0)]);
            max_vzj = std::max(max_vzj, sj.entities().vz[sj.entities().resolve_dense(hj)]);
        }
        CC_CHECK(max_vzj > max_vz0 + 8.0f);
        CC_CHECK(max_vzj > 12.0f);
    }

    // Part C: Deep-water hydrofoil climb/dive (pitch_jump = +1 vs -1) & responsive aquatic turning (moving & in-place).
    {
        cc::WorldConfig wcfg = make_land_cfg();
        wcfg.topology = cc::Topology::Toroidal;
        wcfg.sea_level = 0.99f;
        wcfg.terrain_height_scale = 200.0f;
        cc::Simulation probe(wcfg);
        float deep_x = 128.0f, deep_y = 128.0f, best_depth = 0.0f;
        for (float y = 32.0f; y < 480.0f; y += 32.0f) {
            for (float x = 32.0f; x < 480.0f; x += 32.0f) {
                const float d = probe.fields().sample_water_depth(x, y);
                if (d > best_depth) {
                    best_depth = d;
                    deep_x = x;
                    deep_y = y;
                }
            }
        }
        const float mid_z = probe.fields().sample_height(deep_x, deep_y) + 0.5f * best_depth;

        for (uint32_t arch : {0U, 1U}) {
            cc::Simulation su(wcfg), sd(wcfg), sl(wcfg), sr(wcfg), spl(wcfg);
            const auto hu = su.spawn_entity(make_arch_desc(arch, deep_x, deep_y, mid_z));
            const auto hd = sd.spawn_entity(make_arch_desc(arch, deep_x, deep_y, mid_z));
            const auto hl = sl.spawn_entity(make_arch_desc(arch, deep_x, deep_y, mid_z));
            const auto hr = sr.spawn_entity(make_arch_desc(arch, deep_x, deep_y, mid_z));
            const auto hpl = spl.spawn_entity(make_arch_desc(arch, deep_x, deep_y, mid_z));

            const float z0 = su.entities().z[su.entities().resolve_dense(hu)];
            {
                auto& a = su.entities_mut().actuators[su.entities().resolve_dense(hu)];
                a.gait_drive = 1.0f;
                a.pitch_jump = 1.0f;
            }
            {
                auto& a = sd.entities_mut().actuators[sd.entities().resolve_dense(hd)];
                a.gait_drive = 1.0f;
                a.pitch_jump = -1.0f;
            }
            {
                auto& a = sl.entities_mut().actuators[sl.entities().resolve_dense(hl)];
                a.gait_drive = 1.0f;
                a.turn = 1.0f;
            }
            {
                auto& a = sr.entities_mut().actuators[sr.entities().resolve_dense(hr)];
                a.gait_drive = 1.0f;
                a.turn = -1.0f;
            }
            spl.entities_mut().actuators[spl.entities().resolve_dense(hpl)].turn = 1.0f;

            su.step_n(90);
            sd.step_n(90);
            sl.step_n(90);
            sr.step_n(90);
            spl.step_n(90);

            const uint32_t iu = su.entities().resolve_dense(hu);
            const uint32_t id = sd.entities().resolve_dense(hd);
            CC_CHECK(su.entities().z[iu] > z0 + 8.0f);
            CC_CHECK(su.entities().pitch[iu] > 0.25f);
            CC_CHECK(sd.entities().z[id] < z0 - 8.0f);
            CC_CHECK(sd.entities().pitch[id] < -0.25f);
            CC_CHECK(sl.entities().yaw[sl.entities().resolve_dense(hl)] > 0.60f);
            CC_CHECK(sr.entities().yaw[sr.entities().resolve_dense(hr)] < -0.60f);
            CC_CHECK(spl.entities().yaw[spl.entities().resolve_dense(hpl)] > 0.40f);
        }
    }
}

// 22. Extreme dt Stability, Localized Sculpt Anchor Preservation, and Corner Cliff Host-Parasite Containment.
void test_3d_dt_invariance_sculpt_anchor_locality_and_corner_latch() {
    // Part A: Consistent locomotion across dt = 1/30, 1/60, 1/120 over 2 simulated seconds.
    float dists[3] = {};
    const float dts[3] = {1.0f / 30.0f, 1.0f / 60.0f, 1.0f / 120.0f};
    for (int k = 0; k < 3; ++k) {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 7777ULL;
        cfg.num_threads = 2;
        cfg.max_entities = 32;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 1.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cfg.dt = dts[k];
        cc::Simulation sim(cfg);

        auto d = make_manual_desc(cc::make_quadruped_grazer_blueprint(), 120.0f, 256.0f, 0.0f, 0);
        d.traits = cc::make_quadruped_grazer_traits();
        d.initial_energy_ratio = 0.9f;
        const auto h = sim.spawn_entity(d);
        sim.entities_mut().actuators[sim.entities().resolve_dense(h)].gait_drive = 1.0f;

        const uint64_t steps = static_cast<uint64_t>(std::round(2.0f / dts[k]));
        sim.step_n(steps);
        const uint32_t idx = sim.entities().resolve_dense(h);
        dists[k] = sim.entities().x[idx] - 120.0f;
        CC_CHECK(std::isfinite(sim.entities().z[idx]) && std::abs(sim.entities().roll[idx]) < 0.25f);
    }
    CC_CHECK(dists[0] > 20.0f && dists[1] > 20.0f && dists[2] > 20.0f);
    CC_CHECK(std::abs(dists[0] - dists[1]) < 6.0f);
    CC_CHECK(std::abs(dists[2] - dists[1]) < 6.0f);

    // Part B: Lowering terrain far away must NOT unlatch seafloor-anchored KelpAutotroph,
    // while excavating directly beneath it releases the holdfast cleanly.
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.sea_level = 0.98f;
        cfg.terrain_height_scale = 120.0f;
        cfg.basal_energy_burn = 0.0f;
        cc::Simulation sim(cfg);

        const float kx = 100.0f, ky = 100.0f;
        auto dk = make_manual_desc(cc::make_kelp_autotroph_blueprint(), kx, ky, 0.0f, 0);
        dk.traits = cc::make_kelp_autotroph_traits();
        dk.z = sim.fields().sample_height(kx, ky) + 1.0f;
        const auto hk = sim.spawn_entity(dk);
        sim.entities_mut().actuators[sim.entities().resolve_dense(hk)].latch = 1.0f;
        sim.step_n(20);
        CC_CHECK(sim.entities().latch_type[sim.entities().resolve_dense(hk)] == cc::LatchType::Rock);

        // Far-away lower sculpt must leave Kelp holdfast completely untouched!
        CC_CHECK(sim.apply_terrain_sculpt_brush(400.0f, 400.0f, 32.0f, -15.0f) > 0U);
        CC_CHECK(sim.entities().latch_type[sim.entities().resolve_dense(hk)] == cc::LatchType::Rock);

        // Excavating deeply right underneath the anchor releases it cleanly (no floating anchor).
        CC_CHECK(sim.apply_terrain_sculpt_brush(kx, ky, 40.0f, -80.0f) > 0U);
        CC_CHECK(sim.entities().latch_type[sim.entities().resolve_dense(hk)] == cc::LatchType::None);
    }

    // Part C: Bounded corner steep cliff with latched host-parasite pair remains finite & contained.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 4242ULL;
        cfg.num_threads = 2;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 200.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cfg.dt = 1.0f / 60.0f;
        cc::Simulation sim(cfg);

        CC_CHECK(sim.apply_terrain_sculpt_brush(480.0f, 480.0f, 96.0f, 160.0f) > 0U);

        auto d_host = make_manual_desc(cc::make_quadruped_grazer_blueprint(), 465.0f, 465.0f, 0.78f, 0);
        d_host.traits = cc::make_quadruped_grazer_traits();
        d_host.initial_energy_ratio = 0.9f;
        const auto hh = sim.spawn_entity(d_host);

        auto d_para = make_manual_desc(cc::make_coastal_parasite_blueprint(), 456.0f, 456.0f, 0.78f, 0);
        d_para.traits = cc::make_coastal_parasite_traits();
        d_para.initial_energy_ratio = 0.9f;
        const auto hp = sim.spawn_entity(d_para);

        auto& pool = sim.entities_mut();
        pool.z[pool.resolve_dense(hp)] = pool.z[pool.resolve_dense(hh)];
        pool.actuators[pool.resolve_dense(hh)].gait_drive = 1.0f;
        pool.actuators[pool.resolve_dense(hp)].gait_drive = 1.0f;
        pool.actuators[pool.resolve_dense(hp)].latch = 1.0f;

        const double m0 = sim.compute_stats().total_matter;
        sim.step_n(90);
        const double m1 = sim.compute_stats().total_matter;
        CC_CHECK(std::abs(m1 - m0) / std::max(m0, 1.0) < 1e-4);

        for (uint32_t i = 0; i < pool.count(); ++i) {
            CC_CHECK(std::isfinite(pool.x[i]) && pool.x[i] >= 0.0f && pool.x[i] <= cfg.world_width);
            CC_CHECK(std::isfinite(pool.y[i]) && pool.y[i] >= 0.0f && pool.y[i] <= cfg.world_height);
            CC_CHECK(std::isfinite(pool.z[i]) && pool.z[i] >= sim.fields().sample_height(pool.x[i], pool.y[i]));
            CC_CHECK(std::isfinite(pool.vx[i]) && std::isfinite(pool.vy[i]) && std::isfinite(pool.vz[i]));
        }
    }
}

void test_3d_spore_sac_pitched_launch_and_terrain_clearance() {
    // 1. Upward-pitched SporeSac launches spore higher in Z and with strong positive vz.
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.sea_level = 0.85f;
        cfg.terrain_height_scale = 80.0f;
        cfg.spore_launch_speed = 30.0f;
        cfg.basal_energy_burn = 0.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp{};
        bp.count = 2;
        bp.segments[0] = mk_core(4.5f, 2.0f);
        bp.segments[1] = mk_seg(0, cc::OrganType::SporeSac, 0.8f, 0.0f, 0.0f, 4.0f, 1.5f);
        bp.segments[1].attach_pitch = 1.0f;
        bp = cc::sanitize_blueprint(bp);

        auto d = make_manual_desc(bp, 256.0f, 256.0f, 0.0f, 0);
        d.z = sim.fields().sample_height(256.0f, 256.0f) + 25.0f;
        d.pitch = 0.30f;
        d.initial_energy_ratio = 0.95f;
        d.traits.spore_energy_ratio = 0.40f;
        const auto hp = sim.spawn_entity(d);

        auto& pool = sim.entities_mut();
        const uint32_t pi0 = pool.resolve_dense(hp);
        const float parent_z0 = pool.z[pi0];
        pool.actuators[pi0].want_spore = true;

        sim.step();

        CC_CHECK_EQ(pool.count(), 2U);
        CC_CHECK_EQ(sim.compute_stats().total_spores_launched, 1ULL);
        const uint32_t si = (pool.resolve_dense(hp) == 0U) ? 1U : 0U;
        CC_CHECK(pool.z[si] > parent_z0 + 3.0f);
        CC_CHECK(pool.vz[si] > 18.0f);
    }

    // 2. Downward-pointing SporeSac near terrain still spawns spore safely above terrain_z + clearance!
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 20.0f;
        cfg.spore_launch_speed = 25.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp{};
        bp.count = 2;
        bp.segments[0] = mk_core(4.5f, 2.0f);
        bp.segments[1] = mk_seg(0, cc::OrganType::SporeSac, 0.5f, 0.0f, 0.0f, 4.0f, 1.5f);
        bp.segments[1].attach_pitch = -1.2f;
        bp = cc::sanitize_blueprint(bp);

        auto d = make_manual_desc(bp, 256.0f, 256.0f, 0.0f, 0);
        d.initial_energy_ratio = 0.95f;
        d.traits.spore_energy_ratio = 0.40f;
        const auto hp = sim.spawn_entity(d);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(hp)].want_spore = true;

        sim.step();

        CC_CHECK_EQ(pool.count(), 2U);
        const uint32_t si = (pool.resolve_dense(hp) == 0U) ? 1U : 0U;
        const float tz = sim.fields().sample_height(pool.x[si], pool.y[si]);
        const float core_rz = std::max(0.5f, pool.blueprint[si].segments[0].radius_y);
        CC_CHECK(std::isfinite(pool.z[si]));
        CC_CHECK(pool.z[si] >= tz + core_rz - 1e-4f);
    }

    // 3. Strongly rolled creature (+1.05 rad vs -1.05 rad) with lateral SporeSac:
    //    positive roll tilts left (+Y) SporeSac upward (+Z), negative roll tilts it downward (-Z, terrain-clamped).
    {
        auto run_rolled_case = [](float roll_rad, float& out_dz, float& out_vz) {
            cc::WorldConfig cfg = make_open_calm_config();
            cfg.sea_level = 0.90f;
            cfg.terrain_height_scale = 80.0f;
            cfg.spore_launch_speed = 32.0f;
            cfg.basal_energy_burn = 0.0f;
            cc::Simulation sim(cfg);

            cc::BodyBlueprint bp{};
            bp.bilateral_symmetry = false;
            bp.count = 2;
            bp.segments[0] = mk_core(4.5f, 2.0f);
            bp.segments[1] = mk_seg(0, cc::OrganType::SporeSac, 0.5f, cc::kPi * 0.5f, 0.0f, 4.0f, 1.5f);
            bp = cc::sanitize_blueprint(bp);

            auto d = make_manual_desc(bp, 256.0f, 256.0f, 0.0f, 0);
            d.z = sim.fields().sample_height(256.0f, 256.0f) + 30.0f;
            d.roll = roll_rad;
            d.initial_energy_ratio = 0.95f;
            d.traits.spore_energy_ratio = 0.40f;
            const auto hp = sim.spawn_entity(d);

            auto& pool = sim.entities_mut();
            const uint32_t pi0 = pool.resolve_dense(hp);
            const float pz0 = pool.z[pi0];
            pool.actuators[pi0].want_spore = true;

            sim.step();

            CC_CHECK_EQ(pool.count(), 2U);
            const uint32_t si = (pool.resolve_dense(hp) == 0U) ? 1U : 0U;
            out_dz = pool.z[si] - pz0;
            out_vz = pool.vz[si];
        };

        float dz_up = 0.0f, vz_up = 0.0f;
        float dz_dn = 0.0f, vz_dn = 0.0f;
        run_rolled_case(1.05f, dz_up, vz_up);
        run_rolled_case(-1.05f, dz_dn, vz_dn);
        CC_CHECK(dz_up > 3.5f);
        CC_CHECK(vz_up > 20.0f);
        CC_CHECK(dz_dn < -3.5f);
        CC_CHECK(vz_dn < -15.0f);
    }

    // 4. Strongly rolled creature near Bounded world edge aiming SporeSac out-of-bounds:
    //    must reject launch cleanly with zero energy/biomass/matter loss, and keep all state finite.
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.topology = cc::Topology::Bounded;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 20.0f;
        cfg.spore_launch_speed = 30.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp{};
        bp.bilateral_symmetry = false;
        bp.count = 2;
        bp.segments[0] = mk_core(4.5f, 2.0f);
        bp.segments[1] = mk_seg(0, cc::OrganType::SporeSac, 1.0f, 0.0f, 0.0f, 4.0f, 3.2f);
        bp = cc::sanitize_blueprint(bp);

        auto d = make_manual_desc(bp, cfg.world_width - 5.0f, cfg.world_height - 5.0f, 0.0f, 0);
        d.roll = 1.0f;
        d.pitch = -0.30f;
        d.initial_energy_ratio = 0.95f;
        d.traits.spore_energy_ratio = 0.40f;
        const auto hp = sim.spawn_entity(d);

        auto& pool = sim.entities_mut();
        const uint32_t pi0 = pool.resolve_dense(hp);
        const float e0 = pool.energy[pi0];
        const double m0 = sim.compute_stats().total_matter;
        pool.actuators[pi0].want_spore = true;

        sim.step();

        CC_CHECK_EQ(pool.count(), 1U);
        CC_CHECK_EQ(sim.compute_stats().total_spores_launched, 0ULL);
        CC_CHECK_NEAR(pool.energy[pool.resolve_dense(hp)], e0, 1e-4f);
        const double m1 = sim.compute_stats().total_matter;
        CC_CHECK(std::abs(m1 - m0) / std::max(m0, 1.0) < 1e-4);
    }

    // 5. SporeSac aimed directly into an adjacent rock tile must reject launch cleanly,
    //    and a strongly downward-aimed SporeSac over flat terrain must remain finite & above terrain for 30 ticks.
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.topology = cc::Topology::Bounded;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 30.0f;
        cfg.rock_threshold = 0.55f;
        cfg.spore_launch_speed = 28.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cc::Simulation sim(cfg);

        const auto& fg = sim.fields();
        int open_gx = -1, open_gy = -1;
        for (int gy = 2; gy < static_cast<int>(fg.height()) - 2 && open_gx < 0; ++gy) {
            for (int gx = 2; gx < static_cast<int>(fg.width()) - 2; ++gx) {
                if (!fg.is_rock_cell(gx, gy) && !fg.is_rock_cell(gx - 1, gy) && fg.is_rock_cell(gx + 1, gy)) {
                    open_gx = gx;
                    open_gy = gy;
                    break;
                }
            }
        }
        CC_CHECK(open_gx >= 0);
        if (open_gx >= 0) {
            cc::BodyBlueprint bp{};
            bp.bilateral_symmetry = false;
            bp.count = 2;
            bp.segments[0] = mk_core(4.5f, 2.0f);
            bp.segments[1] = mk_seg(0, cc::OrganType::SporeSac, 1.0f, 0.0f, 0.0f, 4.5f, 1.8f);
            bp = cc::sanitize_blueprint(bp);

            const float px = (static_cast<float>(open_gx) + 0.65f) * fg.cell_width();
            const float py = (static_cast<float>(open_gy) + 0.50f) * fg.cell_height();
            auto d = make_manual_desc(bp, px, py, 0.0f, 0);
            d.initial_energy_ratio = 0.95f;
            d.traits.spore_energy_ratio = 0.40f;
            const auto hp = sim.spawn_entity(d);

            auto& pool = sim.entities_mut();
            const double m0 = sim.compute_stats().total_matter;
            pool.actuators[pool.resolve_dense(hp)].want_spore = true;
            sim.step();

            CC_CHECK_EQ(sim.compute_stats().total_spores_launched, 0ULL);
            const double m1 = sim.compute_stats().total_matter;
            CC_CHECK(std::abs(m1 - m0) / std::max(m0, 1.0) < 1e-4);
        }
    }
}

void test_milestone_b_vocal_ear_launcher_electrogen_crest_and_world_effects() {
    // 1. VocalSac call + AcousticRing + Ear 2.5x hearing range & exact azimuth
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 2.0f;
        cfg.sensor_radius = 60.0f;
        cfg.social_radius = 60.0f;
        cfg.enable_ecology = false;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_vocal{};
        bp_vocal.count = 2;
        bp_vocal.segments[0] = mk_core(4.5f, 1.8f);
        bp_vocal.segments[1] = mk_seg(0, cc::OrganType::VocalSac, 0.8f, 0.0f, 0.0f, 2.0f, 1.0f);
        bp_vocal.segments[1].param = 1U; // Courtship
        bp_vocal = cc::sanitize_blueprint(bp_vocal);

        cc::BodyBlueprint bp_ear{};
        bp_ear.count = 2;
        bp_ear.segments[0] = mk_core(4.5f, 1.8f);
        bp_ear.segments[1] = mk_seg(0, cc::OrganType::Ear, 0.7f, 1.0f, 0.2f, 1.8f, 0.7f);
        bp_ear = cc::sanitize_blueprint(bp_ear);

        cc::BodyBlueprint bp_noear{};
        bp_noear.count = 1;
        bp_noear.segments[0] = mk_core(4.5f, 1.8f);
        bp_noear = cc::sanitize_blueprint(bp_noear);

        // Call radius for param=1 is 60 * 1.35 = 81u. Put listeners at 130u (beyond 81u, within 81*2.5=202.5u).
        auto d_call = make_manual_desc(bp_vocal, 100.0f, 256.0f, 0.0f, 0);
        d_call.species_id = 1;
        d_call.initial_energy_ratio = 0.9f;
        auto d_ear = make_manual_desc(bp_ear, 230.0f, 280.0f, 0.0f, 0);
        d_ear.species_id = 2;
        auto d_noear = make_manual_desc(bp_noear, 230.0f, 280.0f, 0.0f, 0);
        d_noear.species_id = 3;

        const auto h_call = sim.spawn_entity(d_call);
        const auto h_ear = sim.spawn_entity(d_ear);
        const auto h_noear = sim.spawn_entity(d_noear);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h_call)].vocal = 0.90f;

        sim.step(); // Tick 1: emits AcousticEvent & spawns AcousticRing
        CC_CHECK(sim.acoustics().count() >= 1U);
        CC_CHECK(sim.world_effects().count() >= 1U);
        CC_CHECK_EQ(sim.world_effects().kind[0], static_cast<uint8_t>(cc::WorldEffectKind::AcousticRing));
        CC_CHECK(pool.vocal_cooldown[pool.resolve_dense(h_call)] > 0U);

        sim.step(); // Tick 2: Phase 1A senses emitted sound
        const uint32_t ie = pool.resolve_dense(h_ear);
        const uint32_t ine = pool.resolve_dense(h_noear);
        CC_CHECK(pool.sensed_sound_intensity[ie] > 0.15f);
        CC_CHECK_NEAR(pool.sensed_sound_intensity[ine], 0.0f, 1e-5f);
        // Exact azimuth check for Ear listener: caller is at (-130, -24) relative to (230, 280)
        const float expected_ang = std::atan2(-24.0f, -130.0f) / cc::kPi;
        CC_CHECK_NEAR(pool.sensed_sound_ang[ie], expected_ang, 0.02f);
    }

    // 2. BioLauncher Ink/Smoke (param=1): InkCloud blocks Eye LOS ray and clears on expiration
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.sea_level = 0.85f;
        cfg.terrain_height_scale = 80.0f;
        cfg.eye_vision_range = 160.0f;
        cfg.enable_ecology = false;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_obs{};
        bp_obs.count = 2;
        bp_obs.segments[0] = mk_core(4.5f, 1.8f);
        bp_obs.segments[1] = mk_seg(0, cc::OrganType::Eye, 1.0f, 0.0f, 0.0f, 1.8f, 0.7f);
        bp_obs = cc::sanitize_blueprint(bp_obs);

        cc::BodyBlueprint bp_ink{};
        bp_ink.count = 2;
        bp_ink.segments[0] = mk_core(4.5f, 1.8f);
        bp_ink.segments[1] = mk_seg(0, cc::OrganType::BioLauncher, 0.1f, cc::kPi, 0.0f, 2.2f, 0.8f);
        bp_ink.segments[1].param = 1U; // Ink/Smoke
        bp_ink = cc::sanitize_blueprint(bp_ink);

        const float swim_z = sim.fields().sea_level_z() - 18.0f;
        auto d_obs = make_manual_desc(bp_obs, 120.0f, 256.0f, 0.0f, 0);
        d_obs.species_id = 1;
        d_obs.z = swim_z;
        auto d_tgt = make_manual_desc(bp_ink, 210.0f, 256.0f, 0.0f, 0);
        d_tgt.species_id = 2;
        d_tgt.z = swim_z;
        d_tgt.traits.base_r = 1.0f; d_tgt.traits.base_g = 0.1f; d_tgt.traits.base_b = 0.1f;
        d_tgt.use_traits_color = true;
        auto d_mid = make_manual_desc(bp_ink, 165.0f, 256.0f, 0.0f, 0);
        d_mid.species_id = 3;
        d_mid.z = swim_z;
        d_mid.initial_energy_ratio = 0.9f;

        const auto h_obs = sim.spawn_entity(d_obs);
        const auto h_tgt = sim.spawn_entity(d_tgt);
        const auto h_mid = sim.spawn_entity(d_mid);

        // Before ink: observer sees mid creature at 165
        sim.step();
        CC_CHECK(sim.entities().vision[sim.entities().resolve_dense(h_obs)].threat_or_prey.target_class ==
                 cc::VisionTargetClass::Creature);

        // Mid creature releases InkCloud, then moves aside (y=360) leaving the InkCloud directly between obs and tgt
        sim.entities_mut().actuators[sim.entities().resolve_dense(h_mid)].launch = 0.95f;
        sim.step();
        CC_CHECK_EQ(sim.world_effects().ink_count(), 1U);
        const uint32_t im = sim.entities().resolve_dense(h_mid);
        sim.entities_mut().actuators[im].launch = 0.0f;
        sim.entities_mut().y[im] = 380.0f;

        // Next tick: InkCloud directly between (120,256) and (210,256) MUST occlude Eye LOS!
        sim.step();
        CC_CHECK(sim.entities().vision[sim.entities().resolve_dense(h_obs)].threat_or_prey.target_class ==
                 cc::VisionTargetClass::None);

        // Step past InkCloud's 240-tick lifetime: cloud expires and target is visible again!
        sim.step_n(242);
        CC_CHECK_EQ(sim.world_effects().ink_count(), 0U);
        CC_CHECK(sim.entities().vision[sim.entities().resolve_dense(h_obs)].threat_or_prey.target_class ==
                 cc::VisionTargetClass::Creature);
        CC_CHECK_EQ(sim.entities().vision[sim.entities().resolve_dense(h_obs)].threat_or_prey.target_dense,
                    sim.entities().resolve_dense(h_tgt));
    }

    // 3. BioLauncher Silk/Web (param=0) slows (4x drag) & tethers target vs unwebbed twin
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 2.0f;
        cfg.enable_ecology = false;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_web{};
        bp_web.count = 2;
        bp_web.segments[0] = mk_core(4.5f, 1.8f);
        bp_web.segments[1] = mk_seg(0, cc::OrganType::BioLauncher, 1.0f, 0.0f, 0.0f, 2.2f, 0.8f);
        bp_web.segments[1].param = 0U; // Silk/Web
        bp_web = cc::sanitize_blueprint(bp_web);

        const auto bp_runner = cc::make_quadruped_grazer_blueprint();
        auto d_shoot = make_manual_desc(bp_web, 150.0f, 256.0f, 0.0f, 0);
        d_shoot.species_id = 1;
        d_shoot.initial_energy_ratio = 0.9f;
        auto d_victim = make_manual_desc(bp_runner, 178.0f, 256.0f, 0.0f, 0);
        d_victim.species_id = 2;
        auto d_free = make_manual_desc(bp_runner, 178.0f, 340.0f, 0.0f, 0);
        d_free.species_id = 3;

        const auto h_sh = sim.spawn_entity(d_shoot);
        const auto h_vic = sim.spawn_entity(d_victim);
        const auto h_free = sim.spawn_entity(d_free);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h_sh)].launch = 0.95f;
        pool.actuators[pool.resolve_dense(h_vic)].gait_drive = 1.0f;
        pool.actuators[pool.resolve_dense(h_free)].gait_drive = 1.0f;

        // Step until silk projectile hits victim (typically ~10-25 ticks)
        bool hit = false;
        for (int t = 0; t < 40; ++t) {
            sim.step();
            if (pool.web_ticks[pool.resolve_dense(h_vic)] > 0U) {
                hit = true;
                break;
            }
        }
        CC_CHECK(hit);
        const uint32_t iv = pool.resolve_dense(h_vic);
        const uint32_t ifree = pool.resolve_dense(h_free);
        CC_CHECK(pool.web_ticks[iv] > 0U);
        CC_CHECK_EQ(pool.web_ticks[ifree], 0U);
        const float x_vic0 = pool.x[iv];
        const float x_free0 = pool.x[ifree];

        // Over the next 60 ticks while webbed, victim is strongly slowed & tethered vs identical unwebbed twin!
        sim.step_n(60);
        const float dx_vic = pool.x[iv] - x_vic0;
        const float dx_free = pool.x[ifree] - x_free0;
        CC_CHECK(dx_free > 4.0f);
        CC_CHECK(dx_vic < dx_free * 0.55f);
    }

    // 4. BioLauncher Spit Venom (param=2) applies toxin_load scaled by toxin_resistance
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 2.0f;
        cfg.enable_ecology = false;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_spit{};
        bp_spit.count = 2;
        bp_spit.segments[0] = mk_core(4.5f, 1.8f);
        bp_spit.segments[1] = mk_seg(0, cc::OrganType::BioLauncher, 1.0f, 0.0f, 0.0f, 2.2f, 0.8f);
        bp_spit.segments[1].param = 2U; // Spit Venom
        bp_spit = cc::sanitize_blueprint(bp_spit);

        cc::BodyBlueprint bp_tgt{};
        bp_tgt.count = 1;
        bp_tgt.segments[0] = mk_core(5.0f, 2.2f);
        bp_tgt = cc::sanitize_blueprint(bp_tgt);

        auto d_sp1 = make_manual_desc(bp_spit, 150.0f, 200.0f, 0.0f, 0);
        d_sp1.species_id = 1;
        d_sp1.initial_energy_ratio = 0.9f;
        auto d_t1 = make_manual_desc(bp_tgt, 174.0f, 200.0f, 0.0f, 0);
        d_t1.species_id = 2;
        d_t1.traits.toxin_resistance = 0.0f;

        auto d_sp2 = make_manual_desc(bp_spit, 150.0f, 320.0f, 0.0f, 0);
        d_sp2.species_id = 3;
        d_sp2.initial_energy_ratio = 0.9f;
        auto d_t2 = make_manual_desc(bp_tgt, 174.0f, 320.0f, 0.0f, 0);
        d_t2.species_id = 4;
        d_t2.traits.toxin_resistance = 0.90f;

        const auto hs1 = sim.spawn_entity(d_sp1);
        const auto ht1 = sim.spawn_entity(d_t1);
        const auto hs2 = sim.spawn_entity(d_sp2);
        const auto ht2 = sim.spawn_entity(d_t2);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(hs1)].launch = 0.95f;
        pool.actuators[pool.resolve_dense(hs2)].launch = 0.95f;

        sim.step_n(20);
        const float tox_low_res = pool.toxin_load[pool.resolve_dense(ht1)];
        const float tox_hi_res = pool.toxin_load[pool.resolve_dense(ht2)];
        CC_CHECK(tox_low_res > 0.8f);
        CC_CHECK(tox_hi_res > 0.1f && tox_hi_res < tox_low_res * 0.55f);
    }

    // 5. Electrogen bio-electric stun pulse: energy drain + stun_ticks + 2x underwater range
    {
        auto run_shock_case = [](bool underwater, float target_dist) {
            cc::WorldConfig cfg = make_open_calm_config();
            cfg.sea_level = underwater ? 0.85f : 0.0f;
            cfg.terrain_height_scale = underwater ? 80.0f : 2.0f;
            cfg.enable_ecology = false;
            cc::Simulation sim(cfg);

            cc::BodyBlueprint bp_el{};
            bp_el.count = 2;
            bp_el.segments[0] = mk_core(4.5f, 1.8f);
            bp_el.segments[1] = mk_seg(0, cc::OrganType::Electrogen, 0.5f, 0.0f, 0.8f, 2.8f, 1.0f);
            bp_el = cc::sanitize_blueprint(bp_el);

            cc::BodyBlueprint bp_t{};
            bp_t.count = 1;
            bp_t.segments[0] = mk_core(4.5f, 1.8f);
            bp_t = cc::sanitize_blueprint(bp_t);

            auto d_e = make_manual_desc(bp_el, 200.0f, 256.0f, 0.0f, 0);
            d_e.species_id = 1;
            auto d_t = make_manual_desc(bp_t, 200.0f + target_dist, 256.0f, 0.0f, 0);
            d_t.species_id = 2;
            d_e.initial_energy_ratio = 0.9f;
            d_t.initial_energy_ratio = 0.9f;
            if (underwater) {
                const float z_uw = sim.fields().sea_level_z() - 20.0f;
                d_e.z = z_uw;
                d_t.z = z_uw;
            }
            const auto he = sim.spawn_entity(d_e);
            const auto ht = sim.spawn_entity(d_t);
            auto& pool = sim.entities_mut();
            const float e0 = pool.energy[pool.resolve_dense(ht)];
            pool.actuators[pool.resolve_dense(he)].shock = 0.95f;
            sim.step();
            const uint32_t it = pool.resolve_dense(ht);
            return std::pair<uint16_t, float>{pool.stun_ticks[it], e0 - pool.energy[it]};
        };

        // At 18u: hits on dry land!
        const auto [stun_dry_near, drain_dry_near] = run_shock_case(false, 18.0f);
        CC_CHECK(stun_dry_near >= 30U);
        CC_CHECK(drain_dry_near > 1.0f);

        // At 36u: misses on dry land (range=24), HITS underwater (2x range=48)!
        const auto [stun_dry_far, drain_dry_far] = run_shock_case(false, 36.0f);
        const auto [stun_uw_far, drain_uw_far] = run_shock_case(true, 36.0f);
        CC_CHECK_EQ(stun_dry_far, 0U);
        CC_CHECK_NEAR(drain_dry_far, 0.0f, 1e-5f);
        CC_CHECK(stun_uw_far >= 30U);
        CC_CHECK(drain_uw_far > 0.5f);
    }

    // 6. Crest display contrast + SkinPatternType contrast + deep-sea Crest lure attracting Zooplankton
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.sea_level = 0.85f;
        cfg.terrain_height_scale = 80.0f;
        cfg.eye_vision_range = 160.0f;
        cfg.enable_ecology = false;
        cfg.enable_micro_fauna = true;
        cfg.initial_micro_fauna = 0;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_obs{};
        bp_obs.count = 2;
        bp_obs.segments[0] = mk_core(4.5f, 1.8f);
        bp_obs.segments[1] = mk_seg(0, cc::OrganType::Eye, 1.0f, 0.0f, 0.0f, 1.8f, 0.7f);
        bp_obs = cc::sanitize_blueprint(bp_obs);

        cc::BodyBlueprint bp_crest{};
        bp_crest.count = 2;
        bp_crest.segments[0] = mk_core(4.5f, 1.8f);
        bp_crest.segments[1] = mk_seg(0, cc::OrganType::Crest, 0.7f, 0.0f, 0.9f, 2.8f, 1.4f);
        bp_crest = cc::sanitize_blueprint(bp_crest);

        const float z_uw = sim.fields().sea_level_z() - 20.0f;
        auto d_o1 = make_manual_desc(bp_obs, 120.0f, 180.0f, 0.0f, 0);
        d_o1.species_id = 1;
        d_o1.z = z_uw;
        auto d_c_camo = make_manual_desc(bp_crest, 185.0f, 180.0f, 0.0f, 0);
        d_c_camo.species_id = 2;
        d_c_camo.z = z_uw;
        d_c_camo.traits.base_r = 0.45f; d_c_camo.traits.base_g = 0.55f; d_c_camo.traits.base_b = 0.48f;
        d_c_camo.traits.pattern_type = static_cast<uint8_t>(cc::SkinPatternType::Countershaded);
        d_c_camo.traits.pattern_contrast = 0.90f;
        d_c_camo.use_traits_color = true;

        auto d_o2 = make_manual_desc(bp_obs, 120.0f, 320.0f, 0.0f, 0);
        d_o2.species_id = 3;
        d_o2.z = z_uw;
        auto d_c_warn = make_manual_desc(bp_crest, 185.0f, 320.0f, 0.0f, 0);
        d_c_warn.species_id = 4;
        d_c_warn.z = z_uw;
        d_c_warn.traits.base_r = 0.45f; d_c_warn.traits.base_g = 0.55f; d_c_warn.traits.base_b = 0.48f;
        d_c_warn.traits.pattern_type = static_cast<uint8_t>(cc::SkinPatternType::WarningStripes);
        d_c_warn.traits.pattern_contrast = 0.90f;
        d_c_warn.use_traits_color = true;

        const auto ho1 = sim.spawn_entity(d_o1);
        (void)sim.spawn_entity(d_c_camo);
        const auto ho2 = sim.spawn_entity(d_o2);
        const auto hc2 = sim.spawn_entity(d_c_warn);
        sim.entities_mut().actuators[sim.entities().resolve_dense(hc2)].display = 0.95f;
        sim.entities_mut().actuators[sim.entities().resolve_dense(hc2)].color_glow = 0.90f;

        // Spawn Zooplankton near the glowing deep-sea Crest creature (at 225, 320)
        CC_CHECK(sim.micro_fauna_mut().spawn(
            cc::MicroGuild::Zooplankton, 225.0f, 320.0f, z_uw, 0.0f, 0.05f, 1.0f, 0.0f
        ));
        sim.micro_fauna_mut().rebuild_spatial_grid(sim.config());
        const float init_micro_dx = std::abs(sim.micro_fauna().x[0] - 185.0f);

        sim.step_n(25);
        const float c_camo = sim.entities().vision[sim.entities().resolve_dense(ho1)].threat_or_prey.contrast;
        const float c_warn = sim.entities().vision[sim.entities().resolve_dense(ho2)].threat_or_prey.contrast;
        CC_CHECK(c_warn > c_camo + 0.25f);
        // Zooplankton swam noticeably closer to the glowing Crest lure!
        const float end_micro_dx = std::abs(sim.micro_fauna().x[0] - sim.entities().x[sim.entities().resolve_dense(hc2)]);
        CC_CHECK(end_micro_dx < init_micro_dx - 3.0f);
    }

    // 7. WorldEffectPool capacity bounds & visual reserve + strict matter conservation across active organs
    {
        cc::WorldEffectPool we;
        we.init(64U);
        uint32_t rings = 0U;
        for (uint32_t k = 0; k < 100U; ++k) {
            cc::WorldEffectDesc d{};
            d.kind = cc::WorldEffectKind::AcousticRing;
            d.max_age_ticks = 20U;
            if (we.spawn(d)) ++rings;
        }
        // Capacity 64 <= kWorldEffectVisualReserve (64) means visual rings respect reserve; test with 512 capacity:
        we.init(cc::kMaxWorldEffects);
        rings = 0U;
        for (uint32_t k = 0; k < cc::kMaxWorldEffects + 50U; ++k) {
            cc::WorldEffectDesc d{};
            d.kind = cc::WorldEffectKind::AcousticRing;
            d.max_age_ticks = 20U;
            if (we.spawn(d)) ++rings;
        }
        CC_CHECK_EQ(rings, cc::kMaxWorldEffects - cc::kWorldEffectVisualReserve);
        // Gameplay InkCloud can still fill the reserved slots!
        cc::WorldEffectDesc ink{};
        ink.kind = cc::WorldEffectKind::InkCloud;
        ink.max_age_ticks = 120U;
        CC_CHECK(we.spawn(ink));
        CC_CHECK_EQ(we.ink_count(), 1U);
    }

    // 8. WorldEffectPool::despawn_dense incremental ink_indices_ integrity (no stale LOS block)
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.topology = cc::Topology::Toroidal;
        cc::WorldEffectPool we;
        we.init(64U);

        cc::WorldEffectDesc ink{};
        ink.kind = cc::WorldEffectKind::InkCloud;
        ink.x = 100.0f; ink.y = 100.0f; ink.z = 10.0f;
        ink.radius = 12.0f; ink.max_radius = 12.0f; ink.max_age_ticks = 100U;
        CC_CHECK(we.spawn(ink));

        cc::WorldEffectDesc bolt{};
        bolt.kind = cc::WorldEffectKind::SilkProjectile;
        bolt.x = 150.0f; bolt.y = 100.0f; bolt.z = 10.0f;
        bolt.radius = 10.0f; bolt.max_radius = 10.0f; bolt.max_age_ticks = 60U;
        CC_CHECK(we.spawn(bolt));
        CC_CHECK_EQ(we.ink_count(), 1U);
        CC_CHECK(we.ray_blocked_by_ink({80.0f, 100.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 40.0f, cfg));

        // Despawn InkCloud at idx 0: SilkProjectile swaps into idx 0.
        // Without rebuild_ink_index(), ray aimed at SilkProjectile MUST NOT be blocked!
        we.despawn_dense(0U);
        CC_CHECK_EQ(we.count(), 1U);
        CC_CHECK_EQ(we.ink_count(), 0U);
        CC_CHECK(!we.ray_blocked_by_ink({130.0f, 100.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 40.0f, cfg));

        // Repeated spawn+despawn > capacity must never overflow or drop ink tracking
        for (uint32_t iter = 0; iter < 100U; ++iter) {
            CC_CHECK(we.spawn(ink));
            CC_CHECK_EQ(we.ink_count(), 1U);
            CC_CHECK(we.ray_blocked_by_ink({80.0f, 100.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 40.0f, cfg));
            we.despawn_dense(we.count() - 1U);
            CC_CHECK_EQ(we.ink_count(), 0U);
        }
    }

    // 9. Toroidal seam wraparound: InkCloud LOS, SilkProjectile wrap + double-web dedup + death cleanup, Electrogen
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.topology = cc::Topology::Toroidal;
        cfg.sea_level = 0.85f;
        cfg.terrain_height_scale = 80.0f;
        cfg.eye_vision_range = 160.0f;
        cfg.enable_ecology = false;
        cc::Simulation sim(cfg);

        const float swim_z = sim.fields().sea_level_z() - 18.0f;

        // 9a. InkCloud at x=2 blocks Eye LOS from x=505 looking +X toward target at x=18
        cc::WorldEffectDesc seam_ink{};
        seam_ink.kind = cc::WorldEffectKind::InkCloud;
        seam_ink.x = 2.0f; seam_ink.y = 256.0f; seam_ink.z = swim_z;
        seam_ink.radius = 8.0f; seam_ink.max_radius = 12.0f; seam_ink.max_age_ticks = 120U;
        CC_CHECK(sim.world_effects_mut().spawn(seam_ink));
        CC_CHECK(sim.world_effects().ray_blocked_by_ink({505.0f, 256.0f, swim_z}, {1.0f, 0.0f, 0.0f}, 25.0f, cfg));
        CC_CHECK(sim.world_effects().ray_ink_hit_distance({505.0f, 256.0f, swim_z}, {1.0f, 0.0f, 0.0f}, 25.0f, cfg) < 6.0f);

        // 9b. SilkProjectile crosses toroidal x=0/512 seam, double-web deduplicates WebAnchor,
        //     and target death cleans up WebAnchor cleanly.
        cc::BodyBlueprint bp_web{};
        bp_web.count = 2;
        bp_web.segments[0] = mk_core(4.5f, 1.8f);
        bp_web.segments[1] = mk_seg(0, cc::OrganType::BioLauncher, 1.0f, 0.0f, 0.0f, 2.2f, 0.8f);
        bp_web.segments[1].param = 0U;
        bp_web = cc::sanitize_blueprint(bp_web);

        cc::BodyBlueprint bp_tgt{};
        bp_tgt.count = 1;
        bp_tgt.segments[0] = mk_core(5.0f, 2.2f);
        bp_tgt = cc::sanitize_blueprint(bp_tgt);

        auto d_s1 = make_manual_desc(bp_web, 504.0f, 128.0f, 0.0f, 0);
        d_s1.species_id = 1; d_s1.z = swim_z; d_s1.initial_energy_ratio = 0.9f;
        auto d_s2 = make_manual_desc(bp_web, 28.0f, 128.0f, cc::kPi, 0);
        d_s2.species_id = 2; d_s2.z = swim_z; d_s2.initial_energy_ratio = 0.9f;
        auto d_v = make_manual_desc(bp_tgt, 10.0f, 128.0f, 0.0f, 0);
        d_v.species_id = 3; d_v.z = swim_z; d_v.initial_energy_ratio = 0.9f;

        const auto hs1 = sim.spawn_entity(d_s1);
        const auto hs2 = sim.spawn_entity(d_s2);
        const auto hv = sim.spawn_entity(d_v);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(hs1)].launch = 0.95f;
        pool.actuators[pool.resolve_dense(hs2)].launch = 0.95f;

        sim.step_n(25);
        const uint32_t iv = pool.resolve_dense(hv);
        CC_CHECK(pool.web_ticks[iv] > 0U);
        // Exactly ONE WebAnchor for target hv despite TWO SilkProjectiles hitting it!
        uint32_t anchor_cnt = 0U;
        for (uint32_t e = 0; e < sim.world_effects().count(); ++e) {
            if (sim.world_effects().kind[e] == static_cast<uint8_t>(cc::WorldEffectKind::WebAnchor) &&
                sim.world_effects().target_handle[e] == hv) {
                ++anchor_cnt;
                CC_CHECK_NEAR(sim.world_effects().z[e], pool.web_anchor_z[iv], 1e-4f);
            }
        }
        CC_CHECK_EQ(anchor_cnt, 1U);

        // Move webbed target across the toroidal seam and verify elastic tether pulls back across seam!
        pool.x[iv] = 506.0f;
        pool.vx[iv] = 0.0f;
        sim.step();
        const uint32_t iv2 = pool.resolve_dense(hv);
        CC_CHECK(pool.vx[iv2] > 0.5f); // Pulls +X across 512 -> 10 seam

        // Kill webbed target: WebAnchor MUST despawn on next tick with zero dangling handles!
        pool.flags[iv2] = static_cast<uint8_t>(pool.flags[iv2] | cc::kEntityFlagPendingDeath);
        sim.step();
        CC_CHECK(!pool.is_alive(hv));
        uint32_t remaining_anchors = 0U;
        for (uint32_t e = 0; e < sim.world_effects().count(); ++e) {
            if (sim.world_effects().kind[e] == static_cast<uint8_t>(cc::WorldEffectKind::WebAnchor)) {
                ++remaining_anchors;
            }
        }
        CC_CHECK_EQ(remaining_anchors, 0U);

        // 9c. Electrogen shocks across toroidal seam (x=508 -> x=6, dist=10u < 48u)
        cc::BodyBlueprint bp_el{};
        bp_el.count = 2;
        bp_el.segments[0] = mk_core(4.5f, 1.8f);
        bp_el.segments[1] = mk_seg(0, cc::OrganType::Electrogen, 0.5f, 0.0f, 0.8f, 2.8f, 1.0f);
        bp_el = cc::sanitize_blueprint(bp_el);

        auto d_el = make_manual_desc(bp_el, 508.0f, 380.0f, 0.0f, 0);
        d_el.species_id = 4; d_el.z = swim_z; d_el.initial_energy_ratio = 0.9f;
        auto d_ev = make_manual_desc(bp_tgt, 6.0f, 380.0f, 0.0f, 0);
        d_ev.species_id = 5; d_ev.z = swim_z; d_ev.initial_energy_ratio = 0.9f;
        const auto hel = sim.spawn_entity(d_el);
        const auto hev = sim.spawn_entity(d_ev);
        pool.actuators[pool.resolve_dense(hel)].shock = 0.95f;
        sim.step();
        CC_CHECK(pool.stun_ticks[pool.resolve_dense(hev)] >= 30U);
    }

    // 10. FastParallel multi-threaded combat stress with active Milestone B organs & strict matter conservation
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 1024.0f;
        cfg.world_height = 1024.0f;
        cfg.grid_width = 64;
        cfg.grid_height = 64;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Toroidal;
        cfg.seed = 9001ULL;
        cfg.determinism_mode = cc::DeterminismMode::FastParallel;
        cfg.num_threads = 4;
        cfg.initial_entities = 280;
        cfg.max_entities = 600;
        cfg.initial_micro_fauna = 400;
        cfg.enable_ecology = true;
        cfg.enable_reproduction = true;
        cfg.enable_social = true;

        cc::Simulation sim(cfg);
        const double m0 = sim.compute_stats().total_matter;
        sim.step_n(100);
        const double m1 = sim.compute_stats().total_matter;
        const double rel_drift = std::abs(m1 - m0) / std::max(m0, 1.0);
        CC_CHECK(rel_drift < 1e-3);

        const auto& pool = sim.entities();
        for (uint32_t i = 0; i < pool.count(); ++i) {
            CC_CHECK(std::isfinite(pool.x[i]) && std::isfinite(pool.y[i]) && std::isfinite(pool.z[i]));
            CC_CHECK(std::isfinite(pool.vx[i]) && std::isfinite(pool.vy[i]) && std::isfinite(pool.vz[i]));
            CC_CHECK(std::isfinite(pool.energy[i]) && pool.energy[i] >= 0.0f);
            CC_CHECK(pool.stun_ticks[i] <= 120U);
            CC_CHECK(pool.web_ticks[i] <= 300U);
        }
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_muscle_thrust_and_off_center_torque);
    CC_RUN_TEST(test_spike_velocity_mass_scaling_and_armor_reduction);
    CC_RUN_TEST(test_mouth_diet_grazing_scavenging_and_biting);
    CC_RUN_TEST(test_venom_injection_defensive_poison_and_resistance);
    CC_RUN_TEST(test_eye_vision_cone_rock_occlusion_and_biome_camouflage);
    CC_RUN_TEST(test_photosynthesizer_day_night_and_fat_storage);
    CC_RUN_TEST(test_pheromone_gland_3_channels);
    CC_RUN_TEST(test_grip_rock_anchoring_and_host_parasitism);
    CC_RUN_TEST(test_spore_sac_launch_current_drift_and_germination);
    CC_RUN_TEST(test_cell_by_cell_growth_severing_and_matter_conservation);
    CC_RUN_TEST(test_active_coloration_and_dormancy);
    CC_RUN_TEST(test_field_grid_current_advection_conservatively_drifts_matter);
    CC_RUN_TEST(test_eye_off_axis_rock_occlusion_food_and_toroidal_seam);
    CC_RUN_TEST(test_multicell_rock_corridor_rotation_and_interior_grip);
    CC_RUN_TEST(test_pending_death_no_postmortem_actions_and_dormancy_consistency);
    CC_RUN_TEST(test_high_density_32cell_pileup_latch_chains_and_edge_guards);
    CC_RUN_TEST(test_3d_legged_walking_and_steep_cliff_mechanics);
    CC_RUN_TEST(test_3d_finned_swimming_and_severed_limb_limping);
    CC_RUN_TEST(test_3d_gill_lung_oxygen_and_hydration);
    CC_RUN_TEST(test_3d_z_separation_and_ridge_vision_occlusion);
    CC_RUN_TEST(test_3d_all_archetype_steering_hopping_and_hydrofoil_dive);
    CC_RUN_TEST(test_3d_dt_invariance_sculpt_anchor_locality_and_corner_latch);
    CC_RUN_TEST(test_3d_spore_sac_pitched_launch_and_terrain_clearance);
    CC_RUN_TEST(test_milestone_b_vocal_ear_launcher_electrogen_crest_and_world_effects);
    return cc_test::summary("test_cells_and_physics");
}
