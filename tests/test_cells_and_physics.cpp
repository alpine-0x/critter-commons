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
    cfg.seed = 12345ULL;
    cfg.num_threads = 2;
    cfg.max_entities = 256;
    cfg.initial_entities = 0;
    cfg.rock_threshold = 2.0f; // Open water (no rocks)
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

    const cc::VisionReading v_camo = sim.entities().vision[sim.entities().resolve_dense(h_obs)];
    CC_CHECK(v_camo.target_class == cc::VisionTargetClass::None);

    auto& pool = sim.entities_mut();
    const uint32_t ic = pool.resolve_dense(h_camo);
    pool.actuators[ic].color_shift_r = 1.0f;
    pool.actuators[ic].color_glow = 1.0f;
    sim.step();
    sim.step();

    const cc::VisionReading v_glow = sim.entities().vision[sim.entities().resolve_dense(h_obs)];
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
        const cc::VisionReading vr = rsim.entities().vision[rsim.entities().resolve_dense(h_robs)];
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
            const cc::VisionReading vr = sim.entities().vision[sim.entities().resolve_dense(h_obs)];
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
        const cc::VisionReading vf = sim.entities().vision[sim.entities().resolve_dense(h_obs)];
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

        const cc::VisionReading v_seam = pool.vision[pool.resolve_dense(h_obs)];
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
    return cc_test::summary("test_cells_and_physics");
}
