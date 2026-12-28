#include "test_framework.hpp"

#include "cc/simulation.hpp"

#include <cmath>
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

cc::EntitySpawnDesc make_manual_desc(
    const cc::BodyBlueprint& bp,
    float x,
    float y,
    float angle = 0.0f,
    uint32_t grown = 0
) {
    cc::EntitySpawnDesc d{};
    d.x = x;
    d.y = y;
    d.angle = angle;
    d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
    d.use_blueprint = true;
    d.blueprint = cc::sanitize_blueprint(bp);
    d.initial_grown_cells = grown;
    d.cell_radius = 4.0f;
    d.drag_scale = 1.4f;
    d.use_traits_color = true;
    d.initial_energy_ratio = 0.6f;
    return d;
}

// 1. Muscle / Flagellum: directional thrust, off-center CoM lever-arm torque, differential steering & energy cost.
void test_muscle_thrust_and_off_center_torque() {
    cc::WorldConfig cfg = make_open_calm_config();
    cc::Simulation sim(cfg);

    // A: Asymmetric off-center Muscle at (0, 1) (ly > 0), pointing +X (dir 0).
    cc::BodyBlueprint bp_asym{};
    bp_asym.count = 2;
    bp_asym.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_asym.cells[1] = {0, 1, cc::CellType::Muscle, 0, 0};
    const auto h_asym = sim.spawn_entity(make_manual_desc(bp_asym, 100.0f, 100.0f));

    // B: Symmetric pair of Muscles at (-1, 1) and (0, -1), pointing +X (dir 0).
    cc::BodyBlueprint bp_sym{};
    bp_sym.bilateral_symmetry = true;
    bp_sym.count = 2;
    bp_sym.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_sym.cells[1] = {-1, 1, cc::CellType::Muscle, 0, 0};
    const auto h_sym = sim.spawn_entity(make_manual_desc(bp_sym, 250.0f, 100.0f));

    // C: Symmetric pair commanded to turn CCW (turn = +1, thrust = 0).
    const auto h_turn = sim.spawn_entity(make_manual_desc(bp_sym, 250.0f, 250.0f));

    // D: Idle identical twin of A (for energy cost comparison).
    const auto h_idle = sim.spawn_entity(make_manual_desc(bp_asym, 100.0f, 250.0f));

    // E: No muscles at all (Core + Fat) commanded to thrust -> zero acceleration.
    cc::BodyBlueprint bp_nomuscle{};
    bp_nomuscle.count = 2;
    bp_nomuscle.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_nomuscle.cells[1] = {1, 0, cc::CellType::Fat, 0, 0};
    const auto h_nomuscle = sim.spawn_entity(make_manual_desc(bp_nomuscle, 400.0f, 100.0f));

    auto& pool = sim.entities_mut();
    pool.actuators[pool.resolve_dense(h_asym)].thrust = 1.0f;
    pool.actuators[pool.resolve_dense(h_sym)].thrust = 1.0f;
    pool.actuators[pool.resolve_dense(h_turn)].turn = 1.0f;
    pool.actuators[pool.resolve_dense(h_nomuscle)].thrust = 1.0f;
    pool.actuators[pool.resolve_dense(h_nomuscle)].turn = 1.0f;

    sim.step_n(15);

    const uint32_t ia = pool.resolve_dense(h_asym);
    const uint32_t is = pool.resolve_dense(h_sym);
    const uint32_t it = pool.resolve_dense(h_turn);
    const uint32_t ii = pool.resolve_dense(h_idle);
    const uint32_t in = pool.resolve_dense(h_nomuscle);

    // Off-center muscle accelerates forward AND produces negative (CW) physical r x F torque!
    CC_CHECK(pool.vx[ia] > 1.0f);
    CC_CHECK(pool.omega[ia] < -0.1f);
    // Active muscle burns strictly more energy than idle twin.
    CC_CHECK(pool.energy[ia] < pool.energy[ii]);

    // Symmetric muscle pair thrusts purely straight with ~zero angular velocity.
    CC_CHECK(pool.vx[is] > 2.0f);
    CC_CHECK_NEAR(pool.omega[is], 0.0f, 1e-4f);

    // Steering command produces positive CCW angular velocity.
    CC_CHECK(pool.omega[it] > 0.5f);

    // Creature without muscles remains completely stationary in calm water.
    CC_CHECK_NEAR(pool.vx[in], 0.0f, 1e-6f);
    CC_CHECK_NEAR(pool.vy[in], 0.0f, 1e-6f);
    CC_CHECK_NEAR(pool.omega[in], 0.0f, 1e-6f);
}

// 2. Spike / Jaw velocity & mass scaling + Armor / Shell damage reduction + rigid impulse.
void test_spike_velocity_mass_scaling_and_armor_reduction() {
    auto run_impact = [](float approach_speed, bool heavy_attacker, cc::CellType target_cell_type) {
        cc::WorldConfig cfg = make_open_calm_config();
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_att{};
        bp_att.count = heavy_attacker ? 5 : 2;
        bp_att.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_att.cells[1] = {1, 0, cc::CellType::Spike, 0, 0};
        if (heavy_attacker) {
            bp_att.cells[2] = {-1, 0, cc::CellType::Armor, 0, 0};
            bp_att.cells[3] = {0, 1, cc::CellType::Armor, 0, 0};
            bp_att.cells[4] = {0, -1, cc::CellType::Armor, 0, 0};
        }
        auto d_att = make_manual_desc(bp_att, 200.0f, 200.0f, 0.0f);
        d_att.vx = approach_speed;

        cc::BodyBlueprint bp_def{};
        bp_def.count = 2;
        bp_def.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_def.cells[1] = {-1, 0, target_cell_type, 3, 0};
        auto d_def = make_manual_desc(bp_def, 250.0f, 200.0f, 0.0f);
        d_def.vx = 0.0f;

        const auto ha = sim.spawn_entity(d_att);
        const auto hd = sim.spawn_entity(d_def);

        // Place defender so attacker's Spike(1,0) overlaps defender's target cell(-1,0) cleanly by 1.5 units
        // regardless of CoM shift from attacker/defender cell masses!
        auto& pool = sim.entities_mut();
        const uint32_t ia0 = pool.resolve_dense(ha);
        const uint32_t id0 = pool.resolve_dense(hd);
        const float spike_wx = pool.x[ia0] + pool.body[ia0].cell_lx[1];
        const float touch_sep = pool.body[ia0].cell_radius + pool.body[id0].cell_radius - 1.5f;
        pool.x[id0] = spike_wx + touch_sep - pool.body[id0].cell_lx[1];

        const float hp_before = pool.body[id0].cell_hp[1];
        sim.step();

        const uint32_t ia1 = sim.entities().resolve_dense(ha);
        const uint32_t id1 = sim.entities().resolve_dense(hd);
        const float hp_after = sim.entities().body[id1].cell_hp[1];
        const float def_vx = sim.entities().vx[id1];
        const float att_vx = sim.entities().vx[ia1];
        return std::tuple<float, float, float>{hp_before - hp_after, att_vx, def_vx};
    };

    const auto [dmg_slow, att_vx_slow, def_vx_slow] = run_impact(10.0f, false, cc::CellType::Fat);
    const auto [dmg_fast, att_vx_fast, def_vx_fast] = run_impact(65.0f, false, cc::CellType::Fat);
    const auto [dmg_heavy, att_vx_heavy, def_vx_heavy] = run_impact(65.0f, true, cc::CellType::Fat);
    const auto [dmg_armor, att_vx_armor, def_vx_armor] = run_impact(65.0f, false, cc::CellType::Armor);
    (void)att_vx_slow; (void)def_vx_slow; (void)att_vx_heavy; (void)def_vx_heavy;
    (void)att_vx_armor; (void)def_vx_armor;

    // Velocity scaling: faster impact deals strictly more Spike damage.
    CC_CHECK(dmg_slow > 0.5f);
    CC_CHECK(dmg_fast > dmg_slow * 1.5f);

    // Mass scaling: heavier attacker deals strictly more Spike damage at the same speed.
    CC_CHECK(dmg_heavy > dmg_fast * 1.4f);

    // Armor protection: reduces incoming Spike damage by ~68% (ratio ~0.32).
    CC_CHECK(dmg_armor > 0.0f);
    CC_CHECK(dmg_armor < dmg_fast * 0.40f);

    // Rigid-body collision impulse: stationary defender is pushed forward (+vx), attacker slows down!
    CC_CHECK(def_vx_fast > 15.0f);
    CC_CHECK(att_vx_fast < 50.0f);
}

// 3. Mouth: diet-tuned plant grazing, detritus scavenging, and biting enemy cells for ATP energy.
void test_mouth_diet_grazing_scavenging_and_biting() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.initial_plant_biomass = 1.5f;
    cfg.plant_growth_rate = 0.0f;
    cfg.detritus_decay_rate = 0.0f;
    cfg.basal_energy_burn = 0.0f; // Isolate pure ingestion energy gains
    cc::Simulation sim(cfg);

    // Seed detritus evenly across the world.
    for (float& d : sim.fields_mut().detritus_mut()) {
        d = 1.5f;
    }

    cc::BodyBlueprint bp_mouth{};
    bp_mouth.count = 2;
    bp_mouth.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_mouth.cells[1] = {1, 0, cc::CellType::Mouth, 0, 0};

    // Place herbivore over plant-only cell, carnivore over plant-only cell.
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

    // Grazing comparison (plants only)
    clear_detr_at(80.0f, 80.0f);
    clear_detr_at(160.0f, 80.0f);
    auto d_herb_p = make_manual_desc(bp_mouth, 76.0f, 80.0f);
    d_herb_p.traits.diet = 0.0f;
    d_herb_p.initial_energy_ratio = 0.25f;
    auto d_carn_p = make_manual_desc(bp_mouth, 156.0f, 80.0f);
    d_carn_p.traits.diet = 1.0f;
    d_carn_p.initial_energy_ratio = 0.25f;

    // Scavenging comparison (detritus only)
    clear_plant_at(80.0f, 200.0f);
    clear_plant_at(160.0f, 200.0f);
    auto d_herb_d = make_manual_desc(bp_mouth, 76.0f, 200.0f);
    d_herb_d.traits.diet = 0.0f;
    d_herb_d.initial_energy_ratio = 0.25f;
    auto d_carn_d = make_manual_desc(bp_mouth, 156.0f, 200.0f);
    d_carn_d.traits.diet = 1.0f;
    d_carn_d.initial_energy_ratio = 0.25f;

    // Biting comparison (no plant/detritus, carnivore mouth touching soft prey)
    clear_plant_at(320.0f, 320.0f);
    clear_detr_at(320.0f, 320.0f);
    auto d_biter = make_manual_desc(bp_mouth, 315.0f, 320.0f, 0.0f);
    d_biter.traits.diet = 1.0f;
    d_biter.initial_energy_ratio = 0.25f;
    cc::BodyBlueprint bp_prey{};
    bp_prey.count = 2;
    bp_prey.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_prey.cells[1] = {-1, 0, cc::CellType::Fat, 3, 0};
    auto d_prey = make_manual_desc(bp_prey, 330.0f, 320.0f, 0.0f);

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
    const float prey_hp0 = pool.body[pool.resolve_dense(h_pr)].cell_hp[1];

    sim.step_n(20);

    // Herbivore outperforms carnivore on plants; carnivore outperforms herbivore on detritus!
    CC_CHECK(pool.energy[pool.resolve_dense(h_hp)] > pool.energy[pool.resolve_dense(h_cp)] + 0.5f);
    CC_CHECK(pool.energy[pool.resolve_dense(h_cd)] > pool.energy[pool.resolve_dense(h_hd)] + 0.5f);

    // Biting damages prey's Fat cell AND transfers ATP energy to biter!
    CC_CHECK(pool.body[pool.resolve_dense(h_pr)].cell_hp[1] < prey_hp0 - 0.2f);
    CC_CHECK(pool.energy[pool.resolve_dense(h_bt)] > biter_e0 + 0.2f);
}

// 4. Venom / Toxin Gland: offensive injection, toxin_resistance mitigation, ongoing HP/energy drain, and defensive poison on bite.
void test_venom_injection_defensive_poison_and_resistance() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.basal_energy_burn = 0.0f;
    cfg.cell_regen_rate = 0.0f; // Isolate pure toxin HP damage
    cc::Simulation sim(cfg);

    cc::BodyBlueprint bp_venom{};
    bp_venom.count = 2;
    bp_venom.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_venom.cells[1] = {1, 0, cc::CellType::Venom, 0, 0};

    cc::BodyBlueprint bp_victim{};
    bp_victim.count = 2;
    bp_victim.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_victim.cells[1] = {-1, 0, cc::CellType::Fat, 3, 0};

    // Pair 1: Venom attacker touching low-resistance victim.
    auto d_v1 = make_manual_desc(bp_venom, 100.0f, 100.0f);
    auto d_t1 = make_manual_desc(bp_victim, 115.0f, 100.0f);
    d_t1.traits.toxin_resistance = 0.0f;

    // Pair 2: Venom attacker touching high-resistance victim.
    auto d_v2 = make_manual_desc(bp_venom, 100.0f, 250.0f);
    auto d_t2 = make_manual_desc(bp_victim, 115.0f, 250.0f);
    d_t2.traits.toxin_resistance = 0.90f;

    // Pair 3: Defensive poison — Mouth predator biting a passive Venom cell.
    cc::BodyBlueprint bp_biter{};
    bp_biter.count = 2;
    bp_biter.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_biter.cells[1] = {1, 0, cc::CellType::Mouth, 0, 0};
    auto d_biter = make_manual_desc(bp_biter, 300.0f, 100.0f);
    d_biter.traits.diet = 1.0f;
    d_biter.traits.toxin_resistance = 0.0f;

    cc::BodyBlueprint bp_def_venom{};
    bp_def_venom.count = 2;
    bp_def_venom.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_def_venom.cells[1] = {-1, 0, cc::CellType::Venom, 3, 0};
    auto d_def_v = make_manual_desc(bp_def_venom, 315.0f, 100.0f);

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

    const float hp1_before = pool.body[pool.resolve_dense(ht1)].cell_hp[0];
    sim.step_n(30);

    const uint32_t i1 = pool.resolve_dense(ht1);
    const uint32_t i2 = pool.resolve_dense(ht2);
    const uint32_t ib = pool.resolve_dense(hbt);

    CC_CHECK(pool.toxin_load[i1] > 0.5f);
    CC_CHECK(pool.toxin_load[i1] > pool.toxin_load[i2] * 4.0f);
    CC_CHECK(pool.body[i1].cell_hp[0] < hp1_before - 0.1f);
    CC_CHECK(pool.body[i1].cell_hp[0] < pool.body[i2].cell_hp[0]);

    // Defensive poison: biter biting a Venom cell got poisoned!
    CC_CHECK(pool.toxin_load[ib] > 0.5f);
}

// 5. Eye / Sensor: directional cone FOV, biome camouflage contrast, and rock occlusion.
void test_eye_vision_cone_rock_occlusion_and_biome_camouflage() {
    cc::WorldConfig cfg = make_open_calm_config();
    cfg.eye_vision_range = 100.0f;
    cfg.eye_half_fov = 0.7f;
    cc::Simulation sim(cfg);

    cc::BodyBlueprint bp_eye{};
    bp_eye.count = 2;
    bp_eye.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_eye.cells[1] = {1, 0, cc::CellType::Eye, 0, 0}; // Looks along +X

    cc::BodyBlueprint bp_target{};
    bp_target.count = 1;
    bp_target.cells[0] = {0, 0, cc::CellType::Core, 0, 0};

    // Observer at (200, 200) looking +X (angle = 0).
    const auto h_obs = sim.spawn_entity(make_manual_desc(bp_eye, 200.0f, 200.0f, 0.0f));

    // Target 1: Behind observer (at x=150) — outside cone!
    auto d_behind = make_manual_desc(bp_target, 150.0f, 200.0f);
    d_behind.traits.base_r = 1.0f; d_behind.traits.base_g = 0.0f; d_behind.traits.base_b = 0.0f;
    (void)sim.spawn_entity(d_behind);

    // Target 2: Directly ahead at distance 65 (65% of max range), CAMOUFLAGED to match local biome RGB!
    float bg_r = 0.0f, bg_g = 0.0f, bg_b = 0.0f;
    sim.fields().sample_biome_color(269.0f, 200.0f, bg_r, bg_g, bg_b);
    auto d_camo = make_manual_desc(bp_target, 269.0f, 200.0f);
    d_camo.traits.base_r = bg_r;
    d_camo.traits.base_g = bg_g;
    d_camo.traits.base_b = bg_b;
    const auto h_camo = sim.spawn_entity(d_camo);

    sim.step();

    // Observer should NOT see target behind it AND should NOT see camouflaged target at 65% range!
    const cc::VisionReading v_camo = sim.entities().vision[sim.entities().resolve_dense(h_obs)];
    CC_CHECK(v_camo.target_class == cc::VisionTargetClass::None);

    // Now make the same target light up with active bioluminescent glow + red shift -> becomes visible!
    auto& pool = sim.entities_mut();
    const uint32_t ic = pool.resolve_dense(h_camo);
    pool.actuators[ic].color_shift_r = 1.0f;
    pool.actuators[ic].color_glow = 1.0f;
    sim.step(); // Tick 1 updates target's active color_r/g/b
    sim.step(); // Tick 2 observer's Eye sees the glowing target!

    const cc::VisionReading v_glow = sim.entities().vision[sim.entities().resolve_dense(h_obs)];
    CC_CHECK(v_glow.target_class == cc::VisionTargetClass::Creature);
    CC_CHECK(v_glow.contrast > 0.35f);
    CC_CHECK(v_glow.distance < 0.75f);
    CC_CHECK_NEAR(v_glow.rel_angle, 0.0f, 0.15f);

    // Rock occlusion test: in a world with rocks, find a rock cell with passable space on both sides
    // and verify the Eye detects Rock and does NOT see a bright creature behind the rock.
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
    bp_auto.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_auto.cells[1] = {0, 1, cc::CellType::Photosynthesizer, 1, 0};
    bp_auto.cells[2] = {1, -1, cc::CellType::Photosynthesizer, 5, 0};

    cc::BodyBlueprint bp_fat = bp_auto;
    bp_fat.count = 4;
    bp_fat.cells[3] = {-1, 0, cc::CellType::Fat, 3, 0};

    auto d_auto = make_manual_desc(bp_auto, 200.0f, 200.0f);
    d_auto.initial_energy_ratio = 0.3f;
    auto d_fat = make_manual_desc(bp_fat, 300.0f, 200.0f);
    d_fat.initial_energy_ratio = 0.3f;

    const auto h_auto = sim.spawn_entity(d_auto);
    const auto h_fat = sim.spawn_entity(d_fat);

    // Fat cell expands max_energy by exact spec amount (+30.0).
    const float max_e_auto = sim.entities().max_energy[sim.entities().resolve_dense(h_auto)];
    const float max_e_fat = sim.entities().max_energy[sim.entities().resolve_dense(h_fat)];
    CC_CHECK_NEAR(max_e_fat - max_e_auto, cc::cell_spec(cc::CellType::Fat).energy_capacity, 1e-4f);

    // Advance into daytime peak (day_length_ticks=200 => ticks 30..70, dt=1/30 => 1.33s of peak sun).
    sim.step_n(30);
    const float e_day_start = sim.entities().energy[sim.entities().resolve_dense(h_auto)];
    sim.step_n(40);
    const float e_day_end = sim.entities().energy[sim.entities().resolve_dense(h_auto)];
    const float day_gain = e_day_end - e_day_start;

    // Advance into nighttime trough (ticks 130..170).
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
    bp.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp.cells[1] = {1, 0, cc::CellType::PheromoneGland, 0, 0}; // ch 0
    bp.cells[2] = {0, 1, cc::CellType::PheromoneGland, 1, 1}; // ch 1
    bp.cells[3] = {-1, 0, cc::CellType::PheromoneGland, 3, 2}; // ch 2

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
    // Part A: Rock anchoring against strong current (Bounded wall acts as solid anchor surface).
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.topology = cc::Topology::Bounded;
        cfg.current_strength = 35.0f;
        cfg.flow_drag = 1.5f;
        cc::Simulation sim(cfg);

        // Give uniform strong +Y flow along x = 10 to push organisms along the left wall.
        cc::BodyBlueprint bp_grip{};
        bp_grip.count = 2;
        bp_grip.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_grip.cells[1] = {-1, 0, cc::CellType::Grip, 3, 0};

        // Place right next to the left wall (x = 12) so Grip cell touches/adjoins wall.
        auto d_anchor = make_manual_desc(bp_grip, 12.0f, 180.0f, 0.0f);
        d_anchor.vy = 25.0f;
        auto d_free = make_manual_desc(bp_grip, 12.0f, 320.0f, 0.0f);
        d_free.vy = 25.0f;

        const auto h_anchor = sim.spawn_entity(d_anchor);
        const auto h_free = sim.spawn_entity(d_free);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h_anchor)].latch = 1.0f;
        pool.actuators[pool.resolve_dense(h_free)].latch = 0.0f;

        sim.step_n(45);

        const uint32_t ia = pool.resolve_dense(h_anchor);
        const uint32_t ifree = pool.resolve_dense(h_free);
        const float drift_anchor = std::hypot(pool.x[ia] - 12.0f, pool.y[ia] - 180.0f);
        const float drift_free = std::hypot(pool.x[ifree] - 12.0f, pool.y[ifree] - 320.0f);

        CC_CHECK(pool.latch_type[ia] == cc::LatchType::Rock);
        CC_CHECK(pool.latch_type[ifree] == cc::LatchType::None);
        CC_CHECK(drift_anchor < drift_free * 0.35f);
    }

    // Part B: Host parasite latch & energy siphon.
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_para{};
        bp_para.count = 2;
        bp_para.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_para.cells[1] = {1, 0, cc::CellType::Grip, 0, 0};

        cc::BodyBlueprint bp_host{};
        bp_host.count = 3;
        bp_host.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_host.cells[1] = {-1, 0, cc::CellType::Fat, 3, 0};
        bp_host.cells[2] = {1, 0, cc::CellType::Muscle, 0, 0};

        auto d_para = make_manual_desc(bp_para, 200.0f, 200.0f);
        d_para.initial_energy_ratio = 0.25f;
        auto d_host = make_manual_desc(bp_host, 215.0f, 200.0f);
        d_host.initial_energy_ratio = 0.90f;

        const auto hp = sim.spawn_entity(d_para);
        const auto hh = sim.spawn_entity(d_host);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(hp)].latch = 1.0f;
        pool.actuators[pool.resolve_dense(hh)].thrust = 1.0f;

        const float para_e0 = pool.energy[pool.resolve_dense(hp)];
        const float host_e0 = pool.energy[pool.resolve_dense(hh)];

        sim.step_n(90);

        const uint32_t ip = pool.resolve_dense(hp);
        const uint32_t ih = pool.resolve_dense(hh);

        CC_CHECK(pool.latch_type[ip] == cc::LatchType::Host);
        CC_CHECK(pool.energy[ip] > para_e0 + 0.8f);
        CC_CHECK(pool.energy[ih] < host_e0 - 1.0f);
        // Parasite rode along in lockstep with moving host!
        CC_CHECK(pool.x[ih] > 220.0f);
        CC_CHECK(pool.x[ip] > 205.0f);
        CC_CHECK(std::abs(pool.x[ih] - pool.x[ip]) < 20.0f);

        // Releasing latch detaches cleanly.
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

    const auto bp_auto = cc::make_autotroph_blueprint();
    auto d_parent = make_manual_desc(bp_auto, 256.0f, 256.0f, 0.0f, 0);
    d_parent.initial_energy_ratio = 0.95f;
    d_parent.traits.spore_energy_ratio = 0.70f;
    const auto h_parent = sim.spawn_entity(d_parent);

    auto& pool = sim.entities_mut();
    pool.actuators[pool.resolve_dense(h_parent)].want_spore = true;

    const double matter_before = sim.compute_stats().total_matter;
    const float parent_e0 = pool.energy[pool.resolve_dense(h_parent)];

    sim.step(); // Should launch 1 spore!

    CC_CHECK_EQ(pool.count(), 2U);
    CC_CHECK_EQ(sim.compute_stats().total_spores_launched, 1ULL);
    CC_CHECK(pool.energy[pool.resolve_dense(h_parent)] < parent_e0 - cfg.spore_launch_energy * 0.5f);
    CC_CHECK(pool.spore_cooldown[pool.resolve_dense(h_parent)] > 0U);

    // Find the launched spore.
    uint32_t spore_idx = (pool.resolve_dense(h_parent) == 0U) ? 1U : 0U;
    const cc::EntityHandle h_spore = pool.handle_at(spore_idx);
    CC_CHECK((pool.flags[spore_idx] & cc::kEntityFlagSpore) != 0U);
    CC_CHECK_EQ(pool.body[spore_idx].grown_count, 1U);
    CC_CHECK_EQ(pool.parent_id[spore_idx], pool.id[pool.resolve_dense(h_parent)]);

    // Disable further spore launches from parent and let spore drift & germinate!
    pool.actuators[pool.resolve_dense(h_parent)].want_spore = false;
    const float sx0 = pool.x[spore_idx];
    const float sy0 = pool.y[spore_idx];

    sim.step_n(cfg.spore_min_drift_ticks + 15U);

    const uint32_t si = pool.resolve_dense(h_spore);
    CC_CHECK(si != cc::EntityHandle::kInvalidSlot);
    // Spore drifted and germinated!
    const float drift = std::hypot(pool.x[si] - sx0, pool.y[si] - sy0);
    CC_CHECK(drift > 5.0f);
    CC_CHECK((pool.flags[si] & cc::kEntityFlagSpore) == 0U);

    // Total closed-system matter strictly conserved across spore launch, drift, and germination!
    const double matter_after = sim.compute_stats().total_matter;
    CC_CHECK(std::abs(matter_after - matter_before) / matter_before < 1e-4);
}

// 10. Cell-by-cell growth from 1-cell zygote + cell severing & disconnection pruning + matter conservation.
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
    bp.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp.cells[1] = {1, 0, cc::CellType::Mouth, 0, 0};
    bp.cells[2] = {2, 0, cc::CellType::Muscle, 0, 0};
    bp.cells[3] = {3, 0, cc::CellType::Spike, 0, 0};
    bp.cells[4] = {-1, 0, cc::CellType::Fat, 3, 0};

    // Spawn as 1-cell zygote in a lush plant patch!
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

    // Now test live combat cell severing + disconnection pruning + matter conservation!
    // Build a victim with a 4-cell chain Core(0,0) - Eye(-1,0) - Fat(-2,0) - Spike(-3,0)
    // and strike Eye(-1,0) repeatedly with a heavy high-speed Spike attacker.
    cc::WorldConfig scfg = make_open_calm_config();
    scfg.basal_energy_burn = 0.0f;
    scfg.cell_regen_rate = 0.0f;
    scfg.spike_base_damage = 12.0f;
    scfg.detritus_decay_rate = 0.0f;
    scfg.plant_growth_rate = 0.0f;
    cc::Simulation ssim(scfg);

    cc::BodyBlueprint bp_chain{};
    bp_chain.count = 4;
    bp_chain.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_chain.cells[1] = {-1, 0, cc::CellType::Eye, 3, 0};   // Fragile neck (8 HP)
    bp_chain.cells[2] = {-2, 0, cc::CellType::Fat, 3, 0};   // Distal cell 1
    bp_chain.cells[3] = {-3, 0, cc::CellType::Spike, 3, 0}; // Distal cell 2

    cc::BodyBlueprint bp_ram{};
    bp_ram.count = 2;
    bp_ram.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp_ram.cells[1] = {1, 0, cc::CellType::Spike, 0, 0};

    // Place victim at (260, 260) and rammer right below Eye(-1,0) moving +Y so Spike strikes Eye directly.
    auto d_chain = make_manual_desc(bp_chain, 260.0f, 260.0f, 0.0f, 0);
    const auto h_chain = ssim.spawn_entity(d_chain);
    const uint32_t ic0 = ssim.entities().resolve_dense(h_chain);
    const float eye_wx = ssim.entities().x[ic0] + ssim.entities().body[ic0].cell_lx[1];
    const float eye_wy = ssim.entities().y[ic0] + ssim.entities().body[ic0].cell_ly[1];

    // Rammer rotated +pi/2 so its Spike(1,0) points +Y directly into the victim's Eye neck cell!
    auto d_ram = make_manual_desc(bp_ram, eye_wx, eye_wy - 9.0f, cc::kPi * 0.5f, 0);
    d_ram.vy = 55.0f;
    (void)ssim.spawn_entity(d_ram);

    const double smatter0 = ssim.compute_stats().total_matter;
    const double detr0 = ssim.compute_stats().detritus;

    ssim.step_n(3);

    const uint32_t ic1 = ssim.entities().resolve_dense(h_chain);
    CC_CHECK(ic1 != cc::EntityHandle::kInvalidSlot);
    // Neck Eye cell severed AND both distal cells (Fat + Spike) pruned -> only Core remains (1 cell)!
    CC_CHECK_EQ(ssim.entities().body[ic1].grown_count, 1U);
    CC_CHECK(ssim.compute_stats().total_cells_severed >= 3ULL);
    // Severed & pruned cell biomass dropped cleanly into detritus!
    CC_CHECK(ssim.compute_stats().detritus > detr0 + 0.5);
    // Strict closed-system matter conservation across severing & pruning!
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
    bp.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
    bp.cells[1] = {-1, 0, cc::CellType::Muscle, 0, 0};
    bp.cells[2] = {1, 0, cc::CellType::Eye, 0, 0};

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

    pool.actuators[ia0].thrust = 1.0f;
    pool.actuators[ia0].color_shift_r = 1.0f;
    pool.actuators[ia0].color_glow = 1.0f;

    pool.actuators[id0].thrust = 1.0f;
    pool.actuators[id0].color_shift_r = 1.0f;
    pool.actuators[id0].color_glow = 1.0f;
    pool.actuators[id0].want_dormant = true;

    const float e0 = pool.energy[ia0];
    sim.step_n(40);

    const uint32_t ia = pool.resolve_dense(ha);
    const uint32_t id = pool.resolve_dense(hd);

    // Active creature moved and shifted color; dormant creature stayed immobile, reverted to base color, and saved >75% energy!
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

    // Place localized hotspots of dissolved nutrient and detritus at a cell with strong flow.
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

    // Hotspots moved/dispersed downstream along current!
    CC_CHECK(grid.dissolved_nutrient()[hot_idx] < 6.0f);
    CC_CHECK(grid.detritus()[hot_idx] < 6.0f);

    // Exact independent conservation of dissolved nutrient AND detritus!
    CC_CHECK(std::abs(after.dissolved_nutrient - before.dissolved_nutrient) / before.dissolved_nutrient < 1e-5);
    CC_CHECK(std::abs(after.detritus - before.detritus) / before.detritus < 1e-5);
}

// 13. Eye off-axis rock occlusion, Food (detritus) vision, and Toroidal seam vision/collision/latch.
void test_eye_off_axis_rock_occlusion_food_and_toroidal_seam() {
    // Part A: Off-axis rock occlusion — centerline +X is open water, while a rock sits at +25 deg
    // directly between observer and a bright target at +25 deg. Observer MUST NOT see through the rock!
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.rock_threshold = 0.55f;
        cfg.eye_vision_range = 140.0f;
        cfg.eye_half_fov = 0.85f;
        cc::Simulation sim(cfg);

        // Find a grid layout where row gy is open water for [gx-2..gx+4], while (gx, gy+1) is rock
        // and (gx+2, gy+2) is open water (approx +25..30 deg from observer at (gx-2, gy)).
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
            bp_eye.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
            bp_eye.cells[1] = {1, 0, cc::CellType::Eye, 0, 0}; // Looks along +X (open centerline)

            cc::BodyBlueprint bp_tgt{};
            bp_tgt.count = 1;
            bp_tgt.cells[0] = {0, 0, cc::CellType::Core, 0, 0};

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
            // Must NOT see the creature behind the off-axis rock!
            CC_CHECK(vr.target_class != cc::VisionTargetClass::Creature);
        }
    }

    // Part B: Eye detects rich detritus corpse as VisionTargetClass::Food in open water.
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.eye_vision_range = 100.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_eye{};
        bp_eye.count = 2;
        bp_eye.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_eye.cells[1] = {1, 0, cc::CellType::Eye, 0, 0};

        const auto h_obs = sim.spawn_entity(make_manual_desc(bp_eye, 200.0f, 200.0f, 0.0f));
        (void)sim.fields_mut().deposit_detritus(248.0f, 200.0f, 2.5f);

        sim.step();
        const cc::VisionReading vf = sim.entities().vision[sim.entities().resolve_dense(h_obs)];
        CC_CHECK(vf.target_class == cc::VisionTargetClass::Food);
        CC_CHECK(vf.distance < 0.7f);
    }

    // Part C: Toroidal seam wrap-around: Eye vision, multi-cell narrowphase contact, and Grip host latch across x=0/W!
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.eye_vision_range = 100.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_eye{};
        bp_eye.count = 2;
        bp_eye.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_eye.cells[1] = {1, 0, cc::CellType::Eye, 0, 0};

        // Observer at x = 500 looking +X across the seam toward bright target at x = 20 (distance 32).
        const auto h_obs = sim.spawn_entity(make_manual_desc(bp_eye, 500.0f, 128.0f, 0.0f));
        cc::BodyBlueprint bp_t{};
        bp_t.count = 1;
        bp_t.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        auto dt = make_manual_desc(bp_t, 20.0f, 128.0f);
        dt.traits.base_r = 1.0f; dt.traits.base_g = 0.0f; dt.traits.base_b = 0.0f;
        const auto h_tgt = sim.spawn_entity(dt);

        // Parasite at x = 507 and Host at x = 6 (11 units apart across x = 0/512 seam!)
        cc::BodyBlueprint bp_para{};
        bp_para.count = 2;
        bp_para.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_para.cells[1] = {1, 0, cc::CellType::Grip, 0, 0};
        cc::BodyBlueprint bp_host{};
        bp_host.count = 2;
        bp_host.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_host.cells[1] = {-1, 0, cc::CellType::Fat, 3, 0};

        auto dp = make_manual_desc(bp_para, 505.0f, 320.0f, 0.0f);
        dp.initial_energy_ratio = 0.25f;
        auto dh = make_manual_desc(bp_host, 7.0f, 320.0f, 0.0f);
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

// 14. Multi-cell rock collision (rotation, narrow corridor) & interior procedural rock Grip anchoring.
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

    // Part A: Rotating 4-cell bar right next to an interior rock tile — NO cell may penetrate into rock!
    int adj_gx = -1, adj_gy = -1;
    for (int gy = 2; gy < static_cast<int>(fg.height()) - 2; ++gy) {
        for (int gx = 2; gx < static_cast<int>(fg.width()) - 2; ++gx) {
            // Open 2x2 water patch adjacent to a rock on its right (+X)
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
        bp_bar.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_bar.cells[1] = {1, 0, cc::CellType::Fat, 0, 0};
        bp_bar.cells[2] = {2, 0, cc::CellType::Fat, 0, 0};
        bp_bar.cells[3] = {-1, 0, cc::CellType::Muscle, 0, 0};

        // Start oriented vertically (pi/2) right near the rock tile on the right, spinning toward the rock!
        const float px = (static_cast<float>(adj_gx) + 0.55f) * fg.cell_width();
        const float py = (static_cast<float>(adj_gy) + 0.50f) * fg.cell_height();
        auto d_spin = make_manual_desc(bp_bar, px, py, cc::kPi * 0.5f, 0);
        d_spin.omega = -6.0f;
        const auto h_spin = sim.spawn_entity(d_spin);

        // Also test interior-rock Grip anchoring at an interior rock edge!
        cc::BodyBlueprint bp_anchor{};
        bp_anchor.count = 2;
        bp_anchor.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_anchor.cells[1] = {1, 0, cc::CellType::Grip, 0, 0};

        // Find an interior rock edge with strong flow nearby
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
            sim.entities_mut().vx[is_pre] = 35.0f; // Push right against the rock while spinning!
            sim.step();

            // Verify NO grown cell center of the spinning bar is inside a rock tile!
            const uint32_t is = sim.entities().resolve_dense(h_spin);
            const auto& b = sim.entities().body[is];
            const auto& bp = sim.entities().blueprint[is];
            const float ca = std::cos(sim.entities().angle[is]);
            const float sa = std::sin(sim.entities().angle[is]);
            for (uint32_t k = 0; k < bp.count; ++k) {
                if (!b.is_cell_grown(k)) continue;
                const cc::Vec2 off = cc::local_to_world_offset(b.cell_lx[k], b.cell_ly[k], ca, sa);
                CC_CHECK(!sim.fields().is_rock_at(sim.entities().x[is] + off.x, sim.entities().y[is] + off.y));
            }
        }

        const uint32_t ia = sim.entities().resolve_dense(h_anc);
        CC_CHECK(sim.entities().latch_type[ia] == cc::LatchType::Rock);
        CC_CHECK(std::hypot(sim.entities().x[ia] - ax, sim.entities().y[ia] - ay) < 12.0f);
    }

    // Part B: Narrow 1-tile rock corridor (rocks directly above and below an open tile).
    // Search a few seeds so this test always runs on a guaranteed procedural 1-tile corridor!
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
                    bp_wide.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
                    bp_wide.cells[1] = {0, 1, cc::CellType::Fat, 0, 0};
                    bp_wide.cells[2] = {-1, 2, cc::CellType::Fat, 0, 0}; // Wide wingspan > 1 tile (16 units)!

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
                        const float ca = std::cos(csim.entities().angle[iw]);
                        const float sa = std::sin(csim.entities().angle[iw]);
                        for (uint32_t k = 0; k < bp.count; ++k) {
                            if (!b.is_cell_grown(k)) continue;
                            const cc::Vec2 off = cc::local_to_world_offset(b.cell_lx[k], b.cell_ly[k], ca, sa);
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
    // Part A: Parasite with SporeSac & active host latch gets its Core destroyed in Step 2A/2B.
    // Must NOT siphon host in Step 2C and must NOT launch a spore in Step 2D!
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cfg.temp_penalty_rate = 0.0f;
        cfg.graze_rate = 0.0f;
        cfg.spike_base_damage = 40.0f; // Instant Core kill!
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_para{};
        bp_para.count = 3;
        bp_para.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_para.cells[1] = {1, 0, cc::CellType::Grip, 0, 0};
        bp_para.cells[2] = {-1, 0, cc::CellType::SporeSac, 3, 0};

        cc::BodyBlueprint bp_host{};
        bp_host.count = 1;
        bp_host.cells[0] = {0, 0, cc::CellType::Core, 0, 0};

        cc::BodyBlueprint bp_killer{};
        bp_killer.count = 2;
        bp_killer.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_killer.cells[1] = {1, 0, cc::CellType::Spike, 0, 0};

        auto dp = make_manual_desc(bp_para, 200.0f, 200.0f, 0.0f, 0);
        dp.initial_energy_ratio = 0.95f;
        dp.traits.spore_energy_ratio = 0.50f;
        auto dh = make_manual_desc(bp_host, 214.0f, 200.0f, 0.0f, 0);
        dh.initial_energy_ratio = 0.90f;

        const auto hp = sim.spawn_entity(dp);
        const auto hh = sim.spawn_entity(dh);
        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(hp)].latch = 1.0f;

        sim.step(); // Parasite latches onto host
        CC_CHECK(pool.latch_type[pool.resolve_dense(hp)] == cc::LatchType::Host);

        // Now spawn lethal killer whose Spike overlaps parasite's Core directly!
        const uint32_t ip0 = pool.resolve_dense(hp);
        const float core_wx = pool.x[ip0] + pool.body[ip0].cell_lx[0];
        const float core_wy = pool.y[ip0] + pool.body[ip0].cell_ly[0];
        auto dk = make_manual_desc(bp_killer, core_wx, core_wy - 8.0f, cc::kPi * 0.5f, 0);
        dk.vy = 60.0f;
        (void)sim.spawn_entity(dk);

        // Request spore launch on the exact tick parasite's Core is destroyed!
        pool.actuators[pool.resolve_dense(hp)].want_spore = true;
        const float host_e_before = pool.energy[pool.resolve_dense(hh)];
        const double matter_before = sim.compute_stats().total_matter;

        sim.step();

        // Parasite died, launched ZERO spores, siphoned ZERO energy from host, matter conserved!
        CC_CHECK(!pool.is_alive(hp));
        CC_CHECK_EQ(sim.compute_stats().total_spores_launched, 0ULL);
        CC_CHECK_NEAR(pool.energy[pool.resolve_dense(hh)], host_e_before, 1e-4f);
        const double matter_after = sim.compute_stats().total_matter;
        CC_CHECK(std::abs(matter_after - matter_before) / matter_before < 1e-4);
    }

    // Part B: Same-tick dormancy consistency — toggling want_dormant = true must immediately suppress
    // pheromone emission, host siphoning, and commit kEntityFlagDormant even when enable_ecology == false!
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cfg.temp_penalty_rate = 0.0f;
        cfg.graze_rate = 0.0f;
        cfg.enable_ecology = true;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_gland{};
        bp_gland.count = 3;
        bp_gland.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_gland.cells[1] = {1, 0, cc::CellType::Grip, 0, 0};
        bp_gland.cells[2] = {-1, 0, cc::CellType::PheromoneGland, 3, 0};

        cc::BodyBlueprint bp_host{};
        bp_host.count = 1;
        bp_host.cells[0] = {0, 0, cc::CellType::Core, 0, 0};

        const auto hg = sim.spawn_entity(make_manual_desc(bp_gland, 200.0f, 200.0f, 0.0f, 0));
        auto dh = make_manual_desc(bp_host, 214.0f, 200.0f, 0.0f, 0);
        dh.initial_energy_ratio = 0.90f;
        const auto hh = sim.spawn_entity(dh);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(hg)].latch = 1.0f;
        sim.step(); // Latch onto host
        CC_CHECK(pool.latch_type[pool.resolve_dense(hg)] == cc::LatchType::Host);

        // Toggle dormancy ON while still requesting latch & pheromone emission -> must suppress BOTH on THIS tick!
        const uint32_t ig = pool.resolve_dense(hg);
        pool.actuators[ig].want_dormant = true;
        pool.actuators[ig].pheromone_emit[0] = 1.0f;
        const float host_e_before = pool.energy[pool.resolve_dense(hh)];

        sim.step();

        CC_CHECK((pool.flags[pool.resolve_dense(hg)] & cc::kEntityFlagDormant) != 0U);
        CC_CHECK(pool.latch_type[pool.resolve_dense(hg)] == cc::LatchType::None);
        CC_CHECK_NEAR(pool.energy[pool.resolve_dense(hh)], host_e_before, 1e-4f);
        CC_CHECK_NEAR(sim.fields().sample_pheromone(0, 196.0f, 200.0f), 0.0f, 1e-5f);

        // Also check enable_ecology == false still commits kEntityFlagDormant!
        cc::WorldConfig cfg_no_eco = make_open_calm_config();
        cfg_no_eco.enable_ecology = false;
        cc::Simulation sim_no_eco(cfg_no_eco);
        const auto hne = sim_no_eco.spawn_entity(make_manual_desc(bp_host, 100.0f, 100.0f, 0.0f, 0));
        sim_no_eco.entities_mut().actuators[sim_no_eco.entities().resolve_dense(hne)].want_dormant = true;
        sim_no_eco.step();
        CC_CHECK((sim_no_eco.entities().flags[sim_no_eco.entities().resolve_dense(hne)] & cc::kEntityFlagDormant) != 0U);
    }
}

// 16. 32-cell pileup stability, latch chain + mid-tick host severing, bounded growth guard & legacy regen.
void test_high_density_32cell_pileup_latch_chains_and_edge_guards() {
    // Part A: 16 overlapping 25-cell creatures in a tight cluster -> >12 simultaneous contacts!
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
        bp_big.cells[n++] = {0, 0, cc::CellType::Core, 0, 0};
        for (int8_t q = -2; q <= 2 && n < 25; ++q) {
            for (int8_t r = -2; r <= 2 && n < 25; ++r) {
                if (q == 0 && r == 0) continue;
                if (cc::hex_distance(0, 0, q, r) <= 2) {
                    const cc::CellType ct = (n % 5 == 0) ? cc::CellType::Spike
                        : (n % 5 == 1) ? cc::CellType::Armor
                        : (n % 5 == 2) ? cc::CellType::Muscle
                        : cc::CellType::Fat;
                    bp_big.cells[n++] = {q, r, ct, static_cast<uint8_t>(n % 6), 0};
                }
            }
        }
        bp_big.count = n;
        bp_big = cc::sanitize_blueprint(bp_big);
        CC_CHECK(bp_big.count >= 19U);

        auto run_pileup = [&](uint32_t threads) {
            cc::WorldConfig c = cfg;
            c.num_threads = threads;
            cc::Simulation sim(c);

            // Find an open center point away from rocks.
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
                CC_CHECK(std::isfinite(pool.omega[i]));
                CC_CHECK(!sim.fields().is_rock_at(pool.x[i], pool.y[i]));
                CC_CHECK(std::hypot(pool.vx[i], pool.vy[i]) <= cfg.max_speed + 1e-2f);
            }
            return sim.compute_state_hash();
        };

        const uint64_t h1 = run_pileup(1);
        const uint64_t h4 = run_pileup(4);
        CC_CHECK_EQ(h1, h4);
    }

    // Part B: Bounded wall guard for cell-by-cell growth and spore launch!
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.topology = cc::Topology::Bounded;
        cfg.initial_dissolved_nutrient = 3.0f;
        cfg.cell_growth_energy_cost = 2.0f;
        cfg.spore_launch_energy = 4.0f;
        cfg.basal_energy_burn = 0.0f;
        cc::Simulation sim(cfg);

        // Creature flush against the left wall (x = 4.0 = cell_radius), trying to grow (-1, 0) outside x < 0!
        cc::BodyBlueprint bp_grow{};
        bp_grow.count = 2;
        bp_grow.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_grow.cells[1] = {-1, 0, cc::CellType::Fat, 3, 0};
        auto dg = make_manual_desc(bp_grow, 4.0f, 150.0f, 0.0f, 1U);
        dg.initial_energy_ratio = 0.95f;
        dg.traits.growth_energy_ratio = 0.30f;
        const auto hg = sim.spawn_entity(dg);

        // Creature flush against left wall with SporeSac pointing -X (dir 3), trying to launch spore outside x < 0!
        cc::BodyBlueprint bp_sp{};
        bp_sp.count = 2;
        bp_sp.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_sp.cells[1] = {-1, 0, cc::CellType::SporeSac, 3, 0};
        auto ds = make_manual_desc(bp_sp, 12.0f, 300.0f, 0.0f, 0);
        ds.initial_energy_ratio = 0.95f;
        ds.traits.spore_energy_ratio = 0.30f;
        const auto hs = sim.spawn_entity(ds);
        sim.entities_mut().actuators[sim.entities().resolve_dense(hs)].want_spore = true;

        sim.step_n(10);

        // Must NOT grow out-of-bounds cell through left wall, and must NOT launch spore into wall!
        CC_CHECK_EQ(sim.entities().body[sim.entities().resolve_dense(hg)].grown_count, 1U);
        CC_CHECK_EQ(sim.compute_stats().total_spores_launched, 0ULL);
    }

    // Part C: Legacy 1-cell non-blueprint entity at full custom max_hp (10.0) must NOT waste regen energy!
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
        CC_CHECK_NEAR(sim.entities().body[il].cell_hp[0], 10.0f, 1e-4f);
    }

    // Part D: Parasite latch chain A -> B -> C where B's latched cell is severed mid-tick and C dies!
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cfg.graze_rate = 0.0f;
        cfg.cell_regen_rate = 0.0f;
        cfg.spike_base_damage = 30.0f;
        cc::Simulation sim(cfg);

        cc::BodyBlueprint bp_a{};
        bp_a.count = 2;
        bp_a.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_a.cells[1] = {1, 0, cc::CellType::Grip, 0, 0};

        cc::BodyBlueprint bp_b{};
        bp_b.count = 3;
        bp_b.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_b.cells[1] = {-1, 0, cc::CellType::Eye, 3, 0}; // Fragile cell A latches onto
        bp_b.cells[2] = {1, 0, cc::CellType::Grip, 0, 0}; // B latches onto C

        cc::BodyBlueprint bp_c{};
        bp_c.count = 1;
        bp_c.cells[0] = {0, 0, cc::CellType::Core, 0, 0};

        const auto ha = sim.spawn_entity(make_manual_desc(bp_a, 180.0f, 200.0f, 0.0f, 0));
        const auto hb = sim.spawn_entity(make_manual_desc(bp_b, 200.0f, 200.0f, 0.0f, 0));
        const auto hc = sim.spawn_entity(make_manual_desc(bp_c, 214.0f, 200.0f, 0.0f, 0));

        auto& pool = sim.entities_mut();
        // Position A's Grip touching B's Eye(-1,0), and B's Grip touching C's Core(0,0).
        const uint32_t ia0 = pool.resolve_dense(ha);
        const uint32_t ib0 = pool.resolve_dense(hb);
        const uint32_t ic0 = pool.resolve_dense(hc);
        pool.x[ia0] = (pool.x[ib0] + pool.body[ib0].cell_lx[1]) - 6.5f - pool.body[ia0].cell_lx[1];
        pool.x[ic0] = (pool.x[ib0] + pool.body[ib0].cell_lx[2]) + 6.5f;
        pool.actuators[ia0].latch = 1.0f;
        pool.actuators[ib0].latch = 1.0f;

        sim.step();
        CC_CHECK(pool.latch_type[pool.resolve_dense(ha)] == cc::LatchType::Host);
        CC_CHECK(pool.latch_type[pool.resolve_dense(hb)] == cc::LatchType::Host);

        // Sever B's Eye(-1,0) via a Spike attacker AND kill C simultaneously!
        cc::BodyBlueprint bp_ram{};
        bp_ram.count = 2;
        bp_ram.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_ram.cells[1] = {1, 0, cc::CellType::Spike, 0, 0};

        const uint32_t ib1 = pool.resolve_dense(hb);
        const float beye_x = pool.x[ib1] + pool.body[ib1].cell_lx[1];
        const float beye_y = pool.y[ib1] + pool.body[ib1].cell_ly[1];
        auto dram = make_manual_desc(bp_ram, beye_x, beye_y - 9.0f, cc::kPi * 0.5f, 0);
        dram.vy = 50.0f;
        (void)sim.spawn_entity(dram);
        pool.energy[pool.resolve_dense(hc)] = 0.0f; // C starves on this tick!

        const double m0 = sim.compute_stats().total_matter;
        sim.step_n(3);
        const double m1 = sim.compute_stats().total_matter;

        CC_CHECK(!pool.is_alive(hc));
        CC_CHECK(pool.is_alive(ha) && pool.is_alive(hb));
        CC_CHECK(pool.latch_type[pool.resolve_dense(ha)] == cc::LatchType::None);
        CC_CHECK(pool.latch_type[pool.resolve_dense(hb)] == cc::LatchType::None);
        CC_CHECK(std::abs(m1 - m0) / m0 < 1e-4);
    }

    // Part E: Contact slot starvation & positional separation overshoot when 2 big bodies overlap in >12 cell pairs!
    {
        cc::WorldConfig cfg = make_open_calm_config();
        cfg.basal_energy_burn = 0.0f;
        cfg.graze_rate = 0.0f;
        cfg.cell_regen_rate = 0.0f;
        cfg.spike_base_damage = 10.0f;
        cc::Simulation sim(cfg);

        // Build two 19-cell hex disks (radius 2 in hex distance -> 19 cells).
        cc::BodyBlueprint bp_disk{};
        uint8_t n = 0;
        bp_disk.cells[n++] = {0, 0, cc::CellType::Core, 0, 0};
        for (int8_t q = -2; q <= 2; ++q) {
            for (int8_t r = -2; r <= 2; ++r) {
                if (q == 0 && r == 0) continue;
                if (cc::hex_distance(0, 0, q, r) <= 2) {
                    bp_disk.cells[n++] = {q, r, cc::CellType::Fat, 0, 0};
                }
            }
        }
        bp_disk.count = n;
        bp_disk = cc::sanitize_blueprint(bp_disk);

        // Entity 0 and Entity 1 deeply overlap (generating >19 overlapping cell pairs!).
        const auto h0 = sim.spawn_entity(make_manual_desc(bp_disk, 256.0f, 256.0f, 0.0f, 0));
        const auto h1 = sim.spawn_entity(make_manual_desc(bp_disk, 259.0f, 256.0f, 0.0f, 0));

        // Entity 2 is a Spike striker lightly grazing the left edge of Entity 0 (smaller penetration than 0-vs-1!).
        cc::BodyBlueprint bp_spk{};
        bp_spk.count = 2;
        bp_spk.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        bp_spk.cells[1] = {1, 0, cc::CellType::Spike, 0, 0};

        // Find leftmost cell of Entity 0 and place Entity 2's Spike overlapping it by 1.2 units.
        const uint32_t i0 = sim.entities().resolve_dense(h0);
        float min_lx = 0.0f;
        for (uint32_t k = 0; k < bp_disk.count; ++k) {
            min_lx = std::min(min_lx, sim.entities().body[i0].cell_lx[k]);
        }
        auto d2 = make_manual_desc(bp_spk, 256.0f + min_lx - 11.0f, 256.0f, 0.0f, 0);
        d2.vx = 40.0f;
        const auto h2 = sim.spawn_entity(d2);
        const uint32_t i2 = sim.entities().resolve_dense(h2);
        sim.entities_mut().x[i2] = (256.0f + min_lx) - (8.0f - 1.2f) - sim.entities().body[i2].cell_lx[1];

        const float hp0_before = sim.entities().hp[i0];
        const float x0_before = sim.entities().x[i0];
        const float x1_before = sim.entities().x[sim.entities().resolve_dense(h1)];

        sim.step();

        const uint32_t i0_after = sim.entities().resolve_dense(h0);
        const uint32_t i1_after = sim.entities().resolve_dense(h1);
        // 1. Entity 2's Spike contact must NOT be starved out by Entity 1's 19 overlaps!
        CC_CHECK(sim.entities().hp[i0_after] < hp0_before - 1.0f);
        // 2. Positional separation per tick must remain bounded (no 10+ unit teleport jump)!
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
