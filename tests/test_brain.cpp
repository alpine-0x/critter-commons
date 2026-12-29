#include "test_framework.hpp"

#include "cc/acoustics.hpp"
#include "cc/brain.hpp"
#include "cc/genetics.hpp"
#include "cc/persistence.hpp"
#include "cc/simulation.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace {

void test_encoding_sanitization_and_node_names() {
    CC_CHECK_EQ(sizeof(cc::BrainSynapse), 6U);
    CC_CHECK_EQ(cc::kBrainInputCount, 64U);
    CC_CHECK_EQ(cc::kBrainHiddenCount, 20U);
    CC_CHECK_EQ(cc::kBrainOutputCount, 28U);
    CC_CHECK_EQ(cc::kBrainTotalNodes, 112U);

    // Weight Q8.8 round-trip & clamping
    CC_CHECK_NEAR(cc::brain_decode_weight(cc::brain_encode_weight(2.5f)), 2.5f, 0.01f);
    CC_CHECK_NEAR(cc::brain_decode_weight(cc::brain_encode_weight(-4.25f)), -4.25f, 0.01f);
    CC_CHECK_NEAR(cc::brain_decode_weight(cc::brain_encode_weight(99.0f)), 8.0f, 1e-4f);
    CC_CHECK_NEAR(cc::brain_decode_weight(cc::brain_encode_weight(-99.0f)), -8.0f, 1e-4f);
    CC_CHECK_EQ(cc::brain_encode_weight(std::numeric_limits<float>::quiet_NaN()), 0);

    // Plasticity rate Q round-trip & clamping
    CC_CHECK_NEAR(cc::brain_decode_plastic(cc::brain_encode_plastic(0.45f)), 0.45f, 0.01f);
    CC_CHECK_NEAR(cc::brain_decode_plastic(cc::brain_encode_plastic(-0.6f)), -0.6f, 0.01f);
    CC_CHECK_EQ(cc::brain_encode_plastic(std::numeric_limits<float>::quiet_NaN()), 0);

    // Node names sanity
    CC_CHECK(std::string(cc::brain_node_name(cc::S_ENERGY)) == "S_ENERGY");
    CC_CHECK(std::string(cc::brain_node_name(cc::S_THREAT_DIST)) == "S_THREAT_DIST");
    CC_CHECK(std::string(cc::brain_node_name(cc::S_MATE_DIST)) == "S_MATE_DIST");
    CC_CHECK(std::string(cc::brain_node_name(cc::S_OBJ_DIST)) == "S_OBJ_DIST");
    CC_CHECK(std::string(cc::brain_node_name(cc::S_SOUND_INTENSITY)) == "S_SOUND_INTENSITY");
    CC_CHECK(std::string(cc::brain_node_name(cc::D_HUNGER)) == "D_HUNGER");
    CC_CHECK(std::string(cc::brain_node_name(cc::D_FEAR)) == "D_FEAR");
    CC_CHECK(std::string(cc::brain_node_name(cc::H0)) == "H0");
    CC_CHECK(std::string(cc::brain_node_name(cc::O_GAIT_DRIVE)) == "O_GAIT_DRIVE");
    CC_CHECK(std::string(cc::brain_node_name(cc::O_MODULATOR)) == "O_MODULATOR");

    // Sanitization: invalid endpoints, NaNs, duplicate keys merged & canonically sorted
    cc::BrainGenome g{};
    g.active_hidden = 1U; // Below min -> clamped to 2
    g.hidden_tau[0] = std::numeric_limits<float>::quiet_NaN();
    g.hidden_tau[1] = 100.0f;
    g.hidden_bias[0] = 50.0f;
    g.output_bias[0] = -50.0f;
    g.synapse_count = 3U;
    g.synapses[0] = cc::BrainSynapse{cc::S_HP, cc::H0, cc::brain_encode_weight(1.0f), 0, cc::make_synapse_flags(true)};
    g.synapses[1] = cc::BrainSynapse{cc::S_ENERGY, cc::H0, cc::brain_encode_weight(1.5f), 0, cc::make_synapse_flags(true)};
    g.synapses[2] = cc::BrainSynapse{cc::S_ENERGY, cc::H0, cc::brain_encode_weight(0.5f), 20, cc::make_synapse_flags(true)};
    cc::sanitize_brain(g);

    CC_CHECK_EQ(g.active_hidden, cc::kMinActiveHidden);
    CC_CHECK_NEAR(g.hidden_tau[0], 0.5f, 1e-5f);
    CC_CHECK_NEAR(g.hidden_tau[1], cc::kBrainTauMax, 1e-5f);
    CC_CHECK_NEAR(g.hidden_bias[0], cc::kBrainBiasMax, 1e-5f);
    CC_CHECK_NEAR(g.output_bias[0], -cc::kBrainBiasMax, 1e-5f);
    // Duplicate (S_ENERGY, H0) merged into 1 synapse with weight 2.0, sorted before (S_HP, H0)
    CC_CHECK_EQ(g.synapse_count, 2U);
    CC_CHECK_EQ(g.synapses[0].src, cc::S_ENERGY);
    CC_CHECK_NEAR(cc::brain_decode_weight(g.synapses[0].weight_q), 2.0f, 0.01f);
    CC_CHECK_EQ(g.synapses[0].plastic_q, 20);
    CC_CHECK_EQ(g.synapses[1].src, cc::S_HP);
}

void test_ctrnn_leaky_integration_and_persistence() {
    cc::BrainGenome g{};
    g.active_hidden = 2U;
    g.hidden_tau[0] = 0.10f; // Fast neuron
    g.hidden_tau[1] = 4.00f; // Slow memory neuron
    g.synapse_count = 3U;
    g.synapses[0] = cc::BrainSynapse{cc::S_ENERGY, cc::H0, cc::brain_encode_weight(2.0f), 0, cc::make_synapse_flags(true)};
    g.synapses[1] = cc::BrainSynapse{cc::S_ENERGY, cc::H1, cc::brain_encode_weight(2.0f), 0, cc::make_synapse_flags(true)};
    g.synapses[2] = cc::BrainSynapse{cc::H0, cc::O_GAIT_DRIVE, cc::brain_encode_weight(1.5f), 0, cc::make_synapse_flags(true)};
    cc::sanitize_brain(g);

    cc::BrainRuntimeState st{};
    cc::init_brain_runtime(st, g, 1.0f, 1.0f, 0.0f);

    std::array<float, cc::kBrainSensorCount> sensors{};
    sensors[cc::S_ENERGY] = 1.0f;
    cc::BrainDriveContext dctx{};
    dctx.energy_frac = 1.0f;
    dctx.hp_frac = 1.0f;

    std::array<float, cc::kBrainOutputCount> out{};
    const float dt = 0.05f;
    cc::step_brain(g, sensors, dctx, dt, st, out, nullptr, false);

    // Exact exponential leaky integration check
    const float target = std::tanh(2.0f);
    const float exp_h0 = (1.0f - std::exp(-dt / 0.10f)) * target;
    const float exp_h1 = (1.0f - std::exp(-dt / 4.00f)) * target;
    CC_CHECK_NEAR(st.hidden[0], exp_h0, 1e-5f);
    CC_CHECK_NEAR(st.hidden[1], exp_h1, 1e-5f);
    CC_CHECK(st.hidden[0] > st.hidden[1] * 5.0f); // Fast neuron rises much quicker
    // 0-tick reflex latency: output reflects updated hidden state on the same tick
    CC_CHECK_NEAR(out[cc::O_GAIT_DRIVE - cc::kBrainOutputBase], std::tanh(1.5f * exp_h0), 1e-5f);

    // Remove stimulus and verify slow neuron retains persistent memory longer than fast neuron
    sensors[cc::S_ENERGY] = 0.0f;
    for (int step = 0; step < 10; ++step) {
        cc::step_brain(g, sensors, dctx, dt, st, out, nullptr, false);
    }
    CC_CHECK(st.hidden[0] < 0.01f); // Fast neuron decayed
    CC_CHECK(st.hidden[1] > 0.005f); // Slow neuron still remembers
}

void test_homeostatic_drives() {
    // Starving, injured, alarmed, isolated herbivore in dark
    cc::BrainDriveContext d_stress{};
    d_stress.energy_frac = 0.10f;
    d_stress.hp_frac = 0.25f;
    d_stress.alarm = 0.90f;
    d_stress.threat_prox = 0.80f;
    d_stress.threat_dom = 0.60f;
    d_stress.kin_density = 0.0f;
    d_stress.sociability = 0.90f;
    d_stress.sunlight = 0.0f;
    d_stress.repro_ready = true;
    d_stress.is_herbivore = true;
    const auto drives_s = cc::compute_homeostatic_drives(d_stress);
    CC_CHECK(drives_s[0] > 0.85f); // High D_HUNGER
    CC_CHECK(drives_s[1] > 0.85f); // High D_FEAR
    CC_CHECK(drives_s[2] < 0.05f); // Low D_MATING when starving & afraid
    CC_CHECK(drives_s[3] > 0.70f); // High D_SOCIAL when isolated
    CC_CHECK(drives_s[4] > 0.40f); // Elevated D_FATIGUE in dark/low energy

    // Well-fed, safe, mature, surrounded by kin in sunlight
    cc::BrainDriveContext d_calm{};
    d_calm.energy_frac = 0.95f;
    d_calm.hp_frac = 1.0f;
    d_calm.alarm = 0.0f;
    d_calm.kin_density = 1.0f;
    d_calm.sociability = 0.80f;
    d_calm.repro_energy_ratio = 0.65f;
    d_calm.sunlight = 1.0f;
    d_calm.repro_ready = true;
    const auto drives_c = cc::compute_homeostatic_drives(d_calm);
    CC_CHECK(drives_c[0] < 0.10f); // Low D_HUNGER
    CC_CHECK(drives_c[1] < 0.01f); // Zero D_FEAR
    CC_CHECK(drives_c[2] > 0.85f); // High D_MATING
    CC_CHECK(drives_c[3] < 0.01f); // Satisfied D_SOCIAL
    CC_CHECK(drives_c[4] < 0.05f); // Low D_FATIGUE
}

void test_hebbian_taste_aversion_learning() {
    // Test 3-factor neuromodulated Hebbian taste-aversion on AquaticHunter archetype:
    // 1. Seeing bright-red prey initially excites hunting (positive gait/strike).
    // 2. Repeated venomous bites while seeing bright-red prey (dToxin > 0, dHP < 0 -> bio_mod < 0)
    //    shift S_THREAT_R -> H0 strongly negative and S_THREAT_R -> H1 strongly positive.
    // 3. Afterwards, the predator suppresses hunting on red prey while STILL hunting green prey!
    cc::BrainGenome hunter = cc::make_aquatic_hunter_brain();
    cc::BrainRuntimeState st{};
    cc::init_brain_runtime(st, hunter, 0.70f, 1.0f, 0.0f);

    std::array<float, cc::kBrainSensorCount> red_sensors{};
    red_sensors[cc::S_ENERGY] = 0.70f;
    red_sensors[cc::S_HP] = 1.0f;
    red_sensors[cc::S_WATER_DEPTH] = 0.8f;
    red_sensors[cc::S_THREAT_DIST] = 0.85f;
    red_sensors[cc::S_THREAT_ANG] = 0.25f;
    red_sensors[cc::S_THREAT_R] = 0.95f;
    red_sensors[cc::S_THREAT_G] = 0.05f;
    red_sensors[cc::S_THREAT_B] = 0.05f;
    red_sensors[cc::S_THREAT_CONTRAST] = 0.90f;

    cc::BrainDriveContext dctx{};
    dctx.energy_frac = 0.70f;
    dctx.hp_frac = 1.0f;
    dctx.toxin_norm = 0.0f;
    dctx.threat_prox = 0.85f;

    std::array<float, cc::kBrainOutputCount> out_before{};
    for (int t = 0; t < 20; ++t) {
        cc::step_brain(hunter, red_sensors, dctx, 1.0f / 30.0f, st, out_before, nullptr, false);
    }
    const float hunt_before = st.hidden[0];
    CC_CHECK(hunt_before > 0.40f); // Eager to hunt red prey before learning venom

    // Find S_THREAT_R -> H0 synapse index
    uint32_t red_to_hunt_idx = cc::kMaxBrainSynapses;
    for (uint32_t s = 0; s < hunter.synapse_count; ++s) {
        if (hunter.synapses[s].src == cc::S_THREAT_R && hunter.synapses[s].dst == cc::H0) {
            red_to_hunt_idx = s;
            break;
        }
    }
    CC_CHECK(red_to_hunt_idx < hunter.synapse_count);
    const float w_initial = st.live_weights[red_to_hunt_idx];

    // Simulate venomous encounter: toxin climbs & HP drops over 25 ticks while seeing bright red!
    for (int t = 0; t < 25; ++t) {
        dctx.hp_frac = std::max(0.25f, dctx.hp_frac - 0.025f);
        dctx.toxin_norm = std::min(2.0f, dctx.toxin_norm + 0.08f);
        red_sensors[cc::S_HP] = dctx.hp_frac;
        red_sensors[cc::S_TOXIN] = dctx.toxin_norm;
        cc::step_brain(hunter, red_sensors, dctx, 1.0f / 30.0f, st, out_before, nullptr, true);
    }

    const float w_after_venom = st.live_weights[red_to_hunt_idx];
    CC_CHECK(w_after_venom < w_initial - 1.5f); // Strongly learned negative weight!
    CC_CHECK(cc::compute_brain_plasticity_delta(hunter, st) > 0.25f);
    for (uint32_t s = 0; s < hunter.synapse_count; ++s) {
        CC_CHECK(std::isfinite(st.live_weights[s]));
        CC_CHECK(std::abs(st.live_weights[s]) <= cc::kBrainLiveWeightMax + 1e-4f);
    }

    // Recover health/toxin cleanly (reset hidden moods to 0, keep learned live_weights!)
    st.hidden.fill(0.0f);
    dctx.hp_frac = 1.0f;
    dctx.toxin_norm = 0.0f;
    red_sensors[cc::S_HP] = 1.0f;
    red_sensors[cc::S_TOXIN] = 0.0f;

    std::array<float, cc::kBrainOutputCount> out_red_after{};
    for (int t = 0; t < 35; ++t) {
        cc::step_brain(hunter, red_sensors, dctx, 1.0f / 30.0f, st, out_red_after, nullptr, false);
    }
    const float hunt_red_after = st.hidden[0];

    // Now present tasty GREEN prey (low red, high green) with the exact same learned weights!
    st.hidden.fill(0.0f);
    std::array<float, cc::kBrainSensorCount> green_sensors = red_sensors;
    green_sensors[cc::S_THREAT_R] = 0.05f;
    green_sensors[cc::S_THREAT_G] = 0.95f;
    green_sensors[cc::S_THREAT_CONTRAST] = 0.25f;
    std::array<float, cc::kBrainOutputCount> out_green{};
    for (int t = 0; t < 35; ++t) {
        cc::step_brain(hunter, green_sensors, dctx, 1.0f / 30.0f, st, out_green, nullptr, false);
    }
    const float hunt_green = st.hidden[0];

    CC_CHECK(hunt_red_after < hunt_before - 0.50f); // Red prey hunt drive collapsed!
    CC_CHECK(hunt_green > hunt_red_after + 0.50f);  // Still hunts non-red prey eagerly!
}

void test_nan_safety_and_all_14_archetypes() {
    // NaN / Inf sensor inputs must never produce non-finite hidden/outputs/weights
    cc::BrainGenome g = cc::make_raptorial_predator_brain();
    cc::BrainRuntimeState st{};
    cc::init_brain_runtime(st, g);
    std::array<float, cc::kBrainSensorCount> bad_s{};
    bad_s.fill(std::numeric_limits<float>::quiet_NaN());
    bad_s[0] = std::numeric_limits<float>::infinity();
    cc::BrainDriveContext bad_d{};
    bad_d.energy_frac = std::numeric_limits<float>::quiet_NaN();
    std::array<float, cc::kBrainOutputCount> out{};
    cc::step_brain(g, bad_s, bad_d, 1.0f / 60.0f, st, out, nullptr, true);
    for (float y : out) {
        CC_CHECK(std::isfinite(y));
    }
    for (float h : st.hidden) {
        CC_CHECK(std::isfinite(h));
    }

    // All 14 archetypes + aquatic-origin seed are valid, compact, and produce clean descriptions
    for (uint32_t a = 0; a < cc::kArchetypeCount; ++a) {
        const auto brain = cc::make_archetype_brain(a);
        CC_CHECK(brain.synapse_count >= 10U && brain.synapse_count <= cc::kMaxBrainSynapses);
        CC_CHECK(brain.active_hidden >= cc::kMinActiveHidden && brain.active_hidden <= cc::kMaxActiveHidden);
        const std::string desc = cc::describe_brain(brain);
        CC_CHECK(desc.find("CTRNN(") != std::string::npos);
    }
    const auto seed = cc::make_aquatic_origin_seed_brain();
    CC_CHECK(seed.synapse_count >= 10U && seed.synapse_count <= cc::kMaxBrainSynapses);
}

void test_brain_mutation_crossover_and_distance() {
    cc::Rng rng(987654321ULL);
    const cc::BrainGenome a = cc::make_aquatic_hunter_brain();
    const cc::BrainGenome b = cc::make_quadruped_grazer_brain();

    CC_CHECK_NEAR(cc::compute_brain_distance(a, a), 0.0f, 1e-6f);
    const float dab = cc::compute_brain_distance(a, b);
    const float dba = cc::compute_brain_distance(b, a);
    CC_CHECK(dab > 0.25f);
    CC_CHECK_NEAR(dab, dba, 1e-6f);

    // Keyed crossover preserves valid structure and lies between parents
    for (int i = 0; i < 16; ++i) {
        const cc::BrainGenome child = cc::crossover_brains(a, b, rng);
        CC_CHECK(child.synapse_count >= 1U && child.synapse_count <= cc::kMaxBrainSynapses);
        CC_CHECK(child.active_hidden >= cc::kMinActiveHidden && child.active_hidden <= cc::kMaxActiveHidden);
        // Verify canonical sorted unique keys
        for (uint32_t s = 1; s < child.synapse_count; ++s) {
            CC_CHECK(cc::synapse_key(child.synapses[s - 1].src, child.synapses[s - 1].dst) <
                     cc::synapse_key(child.synapses[s].src, child.synapses[s].dst));
        }
    }

    // Repeated mutation exercises continuous & NEAT structural mutations safely
    cc::BrainGenome mut = cc::make_aquatic_origin_seed_brain();
    uint32_t total_muts = 0;
    for (int i = 0; i < 40; ++i) {
        total_muts += cc::mutate_brain(mut, rng, 0.35f);
        CC_CHECK(mut.synapse_count <= cc::kMaxBrainSynapses);
        CC_CHECK(mut.active_hidden >= cc::kMinActiveHidden && mut.active_hidden <= cc::kMaxActiveHidden);
    }
    CC_CHECK(total_muts > 20U);
    CC_CHECK(cc::compute_brain_distance(mut, cc::make_aquatic_origin_seed_brain()) > 0.05f);
}

void test_three_slot_vision_predator_visible_despite_closer_kin_and_rock() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Bounded;
    cfg.seed = 4242ULL;
    cfg.num_threads = 1;
    cfg.max_entities = 64;
    cfg.initial_entities = 0;
    cfg.enable_ecology = false;
    cfg.enable_social = true;
    cfg.sea_level = 0.0f;
    cfg.terrain_height_scale = 2.0f;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 2.0f;
    cfg.eye_vision_range = 160.0f;
    cfg.eye_half_fov = 1.15f;
    cc::Simulation sim(cfg);

    // Observer at (120, 256) facing +X (yaw = 0) with a forward Eye.
    const auto grazer_g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
    const auto pred_g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::RaptorialPredator));

    auto make_desc = [&](float x, float y, uint32_t sp, uint32_t grp, const cc::Genome& g) {
        cc::EntitySpawnDesc d{};
        d.x = x;
        d.y = y;
        d.z = sim.fields().sample_height(x, y) + 6.0f;
        d.yaw = 0.0f;
        d.species_id = sp;
        d.group_id = grp;
        d.use_blueprint = true;
        d.blueprint = g.blueprint;
        d.use_brain = true;
        d.brain = g.brain;
        d.traits = g.traits;
        d.traits.base_r = 0.95f;
        d.traits.base_g = 0.10f;
        d.traits.base_b = 0.10f;
        d.use_traits_color = true;
        d.initial_energy_ratio = 0.85f;
        d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        return d;
    };

    const auto h_obs = sim.spawn_entity(make_desc(120.0f, 256.0f, 1U, 10U, grazer_g));
    // Closer kin/groupmate slightly to the left at distance ~30
    const auto h_kin = sim.spawn_entity(make_desc(148.0f, 268.0f, 1U, 10U, grazer_g));
    // Farther predator slightly to the right at distance ~85 (NOT occluded by kin)
    const auto h_pred = sim.spawn_entity(make_desc(202.0f, 240.0f, 2U, 20U, pred_g));
    CC_CHECK(h_obs.is_valid() && h_kin.is_valid() && h_pred.is_valid());

    // Add detritus food patches in front of the observer's bilateral eyes so food_or_hazard slot also fills!
    (void)sim.fields_mut().deposit_detritus(165.0f, 240.0f, 2.5f);
    (void)sim.fields_mut().deposit_detritus(165.0f, 256.0f, 2.5f);
    (void)sim.fields_mut().deposit_detritus(165.0f, 272.0f, 2.5f);

    sim.step();

    const uint32_t i_obs = sim.entities().resolve_dense(h_obs);
    const uint32_t i_kin = sim.entities().resolve_dense(h_kin);
    const uint32_t i_pred = sim.entities().resolve_dense(h_pred);
    const cc::MultiVisionReading& mv = sim.entities().vision[i_obs];

    // Primary sees the closest target (kin), while threat_or_prey STILL simultaneously sees the predator!
    CC_CHECK(mv.kin_or_mate.target_class == cc::VisionTargetClass::Creature);
    CC_CHECK_EQ(mv.kin_or_mate.target_dense, i_kin);
    CC_CHECK(mv.threat_or_prey.target_class == cc::VisionTargetClass::Creature);
    CC_CHECK_EQ(mv.threat_or_prey.target_dense, i_pred);
    CC_CHECK(mv.threat_or_prey.distance > mv.kin_or_mate.distance);
    CC_CHECK(mv.food_or_hazard.target_class == cc::VisionTargetClass::Food);
}

void test_acoustic_stealth_and_medium_attenuation() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Toroidal;
    cfg.seed = 1337ULL;
    cfg.num_threads = 1;
    cfg.max_entities = 64;
    cfg.initial_entities = 0;
    cfg.enable_ecology = false;
    cfg.sea_level = 0.0f;
    cfg.terrain_height_scale = 2.0f;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 2.0f;
    cfg.sensor_radius = 110.0f;

    // Part A: Direct AcousticField medium attenuation, bearing & self-exclusion
    {
        cc::AcousticField ac;
        ac.init(cfg);
        cc::AcousticEvent ev{};
        ev.x = 200.0f;
        ev.y = 240.0f;
        ev.z = 5.0f;
        ev.intensity = 0.90f;
        ev.radius = 100.0f;
        ev.pitch = 0.60f;
        ev.source_id = 10ULL;
        ev.species_id = 2U;
        ev.kind = cc::SoundKind::Movement;
        ev.is_underwater = 0U;
        CC_CHECK(ac.emit(ev));
        ac.rebuild_spatial_grid(cfg);

        // Self-exclusion: source_id == listener_id hears nothing
        const auto self_r = ac.sense(200.0f, 240.0f, 5.0f, 0.0f, false, 10ULL, 2U, 0U, 0U, 1.0f, cfg);
        CC_CHECK_NEAR(self_r.intensity, 0.0f, 1e-6f);

        // Same medium (air -> air) listener at (200, 200) facing +X hears sound to the LEFT (+0.5 * pi -> +0.5)
        const auto air_r = ac.sense(200.0f, 200.0f, 5.0f, 0.0f, false, 11ULL, 1U, 0U, 0U, 1.0f, cfg);
        CC_CHECK(air_r.intensity > 0.30f);
        CC_CHECK_NEAR(air_r.rel_ang, 0.5f, 0.02f);
        CC_CHECK_NEAR(air_r.is_kin, -1.0f, 1e-5f);

        // Cross-medium (air -> underwater) is strongly attenuated (0.35x)
        const auto uw_r = ac.sense(200.0f, 200.0f, 5.0f, 0.0f, true, 11ULL, 1U, 0U, 0U, 1.0f, cfg);
        CC_CHECK(uw_r.intensity > 0.05f);
        CC_CHECK(uw_r.intensity < air_r.intensity * 0.45f);
    }

    // Part B: End-to-end stealth in Simulation: fast runner emits movement noise, slow creeper is silent!
    {
        cc::Simulation sim(cfg);
        const auto bp = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));

        auto spawn_runner = [&](float x, float y, float vx, float drive, uint32_t sp) {
            cc::EntitySpawnDesc d{};
            d.x = x;
            d.y = y;
            d.z = sim.fields().sample_height(x, y) + 6.0f;
            d.vx = vx;
            d.species_id = sp;
            d.use_blueprint = true;
            d.blueprint = bp;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            const auto h = sim.spawn_entity(d);
            const uint32_t idx = sim.entities().resolve_dense(h);
            sim.entities_mut().actuators[idx].gait_drive = drive;
            return h;
        };

        // Listener + quiet creeping creature nearby
        const auto h_listen = spawn_runner(200.0f, 200.0f, 0.0f, 0.0f, 1U);
        const auto h_stealth = spawn_runner(225.0f, 200.0f, 1.0f, 0.10f, 2U);
        sim.step_n(2);
        const uint32_t il_1 = sim.entities().resolve_dense(h_listen);
        CC_CHECK_NEAR(sim.entities().sensed_sound_intensity[il_1], 0.0f, 1e-5f); // Stealthy creeper is silent!

        // Now sprint the other creature fast -> listener hears it loudly!
        const uint32_t is_1 = sim.entities().resolve_dense(h_stealth);
        sim.entities_mut().vx[is_1] = 28.0f;
        sim.entities_mut().actuators[is_1].gait_drive = 1.0f;
        sim.step_n(2);
        CC_CHECK(!sim.acoustics().is_grid_dirty());
        const uint32_t il_2 = sim.entities().resolve_dense(h_listen);
        CC_CHECK(sim.entities().sensed_sound_intensity[il_2] > 0.15f);
        CC_CHECK_NEAR(sim.entities().sensed_sound_is_kin[il_2], -1.0f, 1e-5f);

        // Acoustic spatial grid must be rebuilt right after Phase 2 so live debug inspection
        // matches .ccworld save/reload bitwise (including active acoustic events!).
        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        cc::BrainDebugState dbg_live{}, dbg_load{};
        CC_CHECK(sim.evaluate_entity_brain_debug(il_2, dbg_live));
        CC_CHECK(loaded->evaluate_entity_brain_debug(loaded->entities().resolve_dense(h_listen), dbg_load));
        CC_CHECK(dbg_live.nodes[cc::S_SOUND_INTENSITY] > 0.15f);
        for (size_t k = 0; k < cc::kBrainTotalNodes; ++k) {
            CC_CHECK_EQ(dbg_live.nodes[k], dbg_load.nodes[k]);
        }
    }

    // Part B2: Single step() starting from 0 acoustic events with enable_social = false
    // must still rebuild the acoustic spatial grid at the end of Phase 2 so live debug
    // inspection matches .ccworld reload bitwise (and spores skip acoustic sensing).
    {
        cc::WorldConfig cfg_no_social = cfg;
        cfg_no_social.enable_social = false;
        cc::Simulation sim(cfg_no_social);
        CC_CHECK_EQ(sim.acoustics().count(), 0U);
        CC_CHECK(!sim.acoustics().is_grid_dirty());

        const auto bp = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
        auto spawn_actor = [&](float x, float y, float vx, float drive, uint32_t sp, uint8_t extra_flags) {
            cc::EntitySpawnDesc d{};
            d.x = x;
            d.y = y;
            d.z = sim.fields().sample_height(x, y) + 6.0f;
            d.vx = vx;
            d.species_id = sp;
            d.use_blueprint = true;
            d.blueprint = bp;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl | extra_flags);
            const auto h = sim.spawn_entity(d);
            const uint32_t idx = sim.entities().resolve_dense(h);
            sim.entities_mut().actuators[idx].gait_drive = drive;
            return h;
        };

        const auto h_listen = spawn_actor(200.0f, 200.0f, 0.0f, 0.0f, 1U, 0U);
        const auto h_sprint = spawn_actor(225.0f, 200.0f, 28.0f, 1.0f, 2U, 0U);
        const auto h_spore = spawn_actor(210.0f, 200.0f, 0.0f, 0.0f, 1U, cc::kEntityFlagSpore);
        CC_CHECK(h_listen.is_valid() && h_sprint.is_valid() && h_spore.is_valid());

        // Single step from 0 acoustic events (empty CSR grid -> emitted sound event on tick 1).
        sim.step();
        CC_CHECK(sim.acoustics().count() > 0U);
        CC_CHECK(!sim.acoustics().is_grid_dirty());

        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);

        // Listener sees the new acoustic event identically in live debug vs reloaded world.
        const uint32_t il_live = sim.entities().resolve_dense(h_listen);
        const uint32_t il_load = loaded->entities().resolve_dense(h_listen);
        cc::BrainDebugState dbg_live{}, dbg_load{};
        CC_CHECK(sim.evaluate_entity_brain_debug(il_live, dbg_live));
        CC_CHECK(loaded->evaluate_entity_brain_debug(il_load, dbg_load));
        CC_CHECK(dbg_live.nodes[cc::S_SOUND_INTENSITY] > 0.15f);
        CC_CHECK_NEAR(dbg_live.nodes[cc::S_SOUND_IS_KIN], -1.0f, 1e-5f);
        for (size_t k = 0; k < cc::kBrainTotalNodes; ++k) {
            CC_CHECK_EQ(dbg_live.nodes[k], dbg_load.nodes[k]);
        }

        // Spore skips acoustic sensing in evaluate_entity_brain_debug(), matching phase1_parallel_compute().
        const uint32_t isp_live = sim.entities().resolve_dense(h_spore);
        const uint32_t isp_load = loaded->entities().resolve_dense(h_spore);
        cc::BrainDebugState dbg_sp_live{}, dbg_sp_load{};
        CC_CHECK(sim.evaluate_entity_brain_debug(isp_live, dbg_sp_live));
        CC_CHECK(loaded->evaluate_entity_brain_debug(isp_load, dbg_sp_load));
        CC_CHECK_NEAR(dbg_sp_live.nodes[cc::S_SOUND_INTENSITY], 0.0f, 1e-6f);
        CC_CHECK_NEAR(dbg_sp_live.nodes[cc::S_SOUND_ANG], 0.0f, 1e-6f);
        CC_CHECK_NEAR(dbg_sp_live.nodes[cc::S_SOUND_PITCH], 0.0f, 1e-6f);
        CC_CHECK_NEAR(dbg_sp_live.nodes[cc::S_SOUND_IS_KIN], 0.0f, 1e-6f);
        for (size_t k = 0; k < cc::kBrainTotalNodes; ++k) {
            CC_CHECK_EQ(dbg_sp_live.nodes[k], dbg_sp_load.nodes[k]);
        }

        // Next tick Phase 1A also observes the sound for listener and stays silent for spore.
        sim.step();
        CC_CHECK(!sim.acoustics().is_grid_dirty());
        CC_CHECK(sim.entities().sensed_sound_intensity[sim.entities().resolve_dense(h_listen)] > 0.15f);
        CC_CHECK_NEAR(sim.entities().sensed_sound_intensity[sim.entities().resolve_dense(h_spore)], 0.0f, 1e-6f);
    }

    // Part C: AcousticField capacity overflow (>1024 concurrent events) stays bounded & deterministic
    {
        cc::AcousticField ac;
        ac.init(cfg);
        uint32_t accepted = 0;
        for (uint32_t i = 0; i < cc::kMaxAcousticEvents + 200U; ++i) {
            cc::AcousticEvent ev{};
            ev.x = static_cast<float>((i * 17U) % 500U);
            ev.y = static_cast<float>((i * 31U) % 500U);
            ev.z = 5.0f;
            ev.intensity = 0.5f;
            ev.radius = 60.0f;
            ev.pitch = 0.3f;
            ev.source_id = static_cast<uint64_t>(i + 1U);
            if (ac.emit(ev)) {
                ++accepted;
            }
        }
        CC_CHECK_EQ(accepted, cc::kMaxAcousticEvents);
        CC_CHECK_EQ(ac.count(), cc::kMaxAcousticEvents);
        ac.rebuild_spatial_grid(cfg);
        const auto res = ac.sense(200.0f, 200.0f, 5.0f, 0.0f, false, 999999ULL, 0U, 0U, 0U, 1.0f, cfg);
        CC_CHECK(std::isfinite(res.intensity) && res.intensity >= 0.0f && res.intensity <= 1.0f);
    }
}

void test_all_archetype_habitat_behaviors() {
    auto eval_steady = [](const cc::BrainGenome& brain,
                          const std::array<float, cc::kBrainSensorCount>& s,
                          const cc::BrainDriveContext& dctx) {
        cc::BrainRuntimeState st{};
        cc::init_brain_runtime(st, brain, dctx.energy_frac, dctx.hp_frac, dctx.toxin_norm);
        std::array<float, cc::kBrainOutputCount> out{};
        for (int t = 0; t < 180; ++t) {
            cc::step_brain(brain, s, dctx, 1.0f / 30.0f, st, out, nullptr, false);
        }
        return cc::actuators_from_brain_outputs(out);
    };

    // 1. Calm native habitat sanity across ALL 14 archetypes + Aquatic-Origin Seed
    for (uint32_t a = 0; a <= cc::kArchetypeCount; ++a) {
        const bool is_seed = (a == cc::kArchetypeCount);
        const cc::Genome g = is_seed ? cc::make_aquatic_origin_seed_genome() : cc::make_archetype_genome(a);
        const bool is_plant = (a == static_cast<uint32_t>(cc::ArchetypeKind::KelpAutotroph) ||
                               a == static_cast<uint32_t>(cc::ArchetypeKind::CanopyFlora));
        const bool is_aquatic = g.traits.aquatic_terrestrial < 0.35f;
        const bool is_flyer = (a == static_cast<uint32_t>(cc::ArchetypeKind::SkyGlider) ||
                               a == static_cast<uint32_t>(cc::ArchetypeKind::AerialRaptor) ||
                               a == static_cast<uint32_t>(cc::ArchetypeKind::HoverInsect));

        std::array<float, cc::kBrainSensorCount> s{};
        s[cc::S_ENERGY] = 0.70f;
        s[cc::S_HP] = 1.0f;
        s[cc::S_OXYGEN] = 1.0f;
        s[cc::S_HYDRATION] = 1.0f;
        s[cc::S_SUN] = 0.8f;
        s[cc::S_WATER_DEPTH] = is_aquatic ? 1.0f : -1.0f;
        s[cc::S_ALTITUDE] = (a == static_cast<uint32_t>(cc::ArchetypeKind::HoverInsect)) ? 0.18f
                          : (is_flyer ? 0.32f : 0.0f);
        s[cc::S_LIMB_CONTACT] = (!is_aquatic && !is_flyer) ? 1.0f : 0.0f;

        cc::BrainDriveContext dctx{};
        dctx.energy_frac = 0.70f;
        dctx.hp_frac = 1.0f;
        dctx.oxygen = 1.0f;
        dctx.hydration = 1.0f;
        dctx.sunlight = 0.8f;
        dctx.is_herbivore = (g.traits.diet < 0.45f);

        const cc::ActuatorState act = eval_steady(g.brain, s, dctx);
        if (is_plant) {
            CC_CHECK(act.latch > 0.50f); // Anchored in native habitat
            CC_CHECK(!act.want_dormant); // Awake in bright sunlight
        } else {
            // Motile creatures must move FORWARD (never backwards) and NOT spin in circles when calm!
            CC_CHECK(act.gait_drive > 0.25f);
            CC_CHECK(std::abs(act.turn) < 0.20f);
            CC_CHECK(act.limb_action <= 0.20f);
            CC_CHECK(act.social_signal < 0.50f);
            if (!is_flyer) {
                CC_CHECK(std::abs(act.pitch_jump) < 0.25f);
            } else {
                // Flyers at cruise altitude must NOT nose-dive violently into the ground!
                CC_CHECK(act.pitch_jump > -0.35f);
                // Flyers at very low altitude must climb strongly!
                auto s_low = s;
                s_low[cc::S_ALTITUDE] = 0.02f;
                const cc::ActuatorState act_low = eval_steady(g.brain, s_low, dctx);
                CC_CHECK(act_low.pitch_jump > 0.55f);
                CC_CHECK(act_low.gait_drive > 0.65f);
            }
        }
    }

    // 2. Hazard, grazing, and flee responses on QuadrupedGrazer
    {
        const cc::Genome g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
        std::array<float, cc::kBrainSensorCount> s{};
        s[cc::S_ENERGY] = 0.70f;
        s[cc::S_HP] = 1.0f;
        s[cc::S_OXYGEN] = 1.0f;
        s[cc::S_HYDRATION] = 1.0f;
        s[cc::S_WATER_DEPTH] = -1.0f;
        cc::BrainDriveContext dctx{};
        dctx.energy_frac = 0.70f;
        dctx.hp_frac = 1.0f;
        dctx.oxygen = 1.0f;
        dctx.hydration = 1.0f;
        dctx.is_herbivore = true;

        const cc::ActuatorState calm = eval_steady(g.brain, s, dctx);

        auto s_plant = s;
        s_plant[cc::S_PLANT] = 0.85f;
        const cc::ActuatorState graze = eval_steady(g.brain, s_plant, dctx);
        CC_CHECK(graze.gait_drive < calm.gait_drive - 0.15f); // Slows down to graze

        auto s_water = s;
        s_water[cc::S_WATER_DEPTH] = 0.8f;
        const cc::ActuatorState water = eval_steady(g.brain, s_water, dctx);
        CC_CHECK(std::abs(water.turn) > 0.55f);
        CC_CHECK(water.pitch_jump > 0.45f); // Turns & hops out of water

        auto s_fear = s;
        s_fear[cc::S_ALARM] = 1.0f;
        s_fear[cc::S_THREAT_DIST] = 0.8f;
        s_fear[cc::S_THREAT_ANG] = 0.4f;
        auto d_fear = dctx;
        d_fear.alarm = 1.0f;
        d_fear.threat_prox = 0.8f;
        const cc::ActuatorState flee = eval_steady(g.brain, s_fear, d_fear);
        CC_CHECK(flee.gait_drive > 0.80f);
        CC_CHECK(flee.turn < -0.45f); // Steers away from threat on the left
        CC_CHECK(flee.social_signal > 0.55f);
    }
}

void test_inactive_hidden_plasticity_and_toxin_recovery() {
    // Part A: Synapses targeting/sourcing inactive hidden neurons must NOT mutate live_weights
    {
        cc::BrainGenome bg{};
        bg.active_hidden = 2U; // H0, H1 active; H5 inactive
        bg.synapse_count = 2U;
        bg.synapses[0] = cc::BrainSynapse{
            cc::S_THREAT_R, cc::H5, cc::brain_encode_weight(0.5f),
            cc::brain_encode_plastic(0.5f), cc::make_synapse_flags(true, cc::PlasticityRule::ModulatedOnly)
        };
        bg.synapses[1] = cc::BrainSynapse{
            cc::H5, cc::O_GAIT_DRIVE, cc::brain_encode_weight(0.5f),
            cc::brain_encode_plastic(0.5f), cc::make_synapse_flags(true, cc::PlasticityRule::Hebbian)
        };
        cc::sanitize_brain(bg);

        cc::BrainRuntimeState st{};
        cc::init_brain_runtime(st, bg, 0.5f, 1.0f, 0.0f);
        const float w0_before = st.live_weights[0];
        const float w1_before = st.live_weights[1];

        std::array<float, cc::kBrainSensorCount> s{};
        s[cc::S_THREAT_R] = 1.0f;
        cc::BrainDriveContext dctx{};
        dctx.energy_frac = 0.5f;
        dctx.hp_frac = 0.4f;
        dctx.toxin_norm = 1.0f;
        std::array<float, cc::kBrainOutputCount> out{};
        cc::step_brain(bg, s, dctx, 1.0f / 30.0f, st, out, nullptr, true);

        CC_CHECK_EQ(st.live_weights[0], w0_before);
        CC_CHECK_EQ(st.live_weights[1], w1_before);
        CC_CHECK_NEAR(cc::compute_brain_plasticity_delta(bg, st), 0.0f, 1e-6f);
    }

    // Part B: Toxin decay during recovery must NOT over-generalize aversion to harmless green prey
    {
        const cc::BrainGenome hunter = cc::make_aquatic_hunter_brain();
        cc::BrainRuntimeState st{};
        cc::init_brain_runtime(st, hunter, 0.70f, 1.0f, 1.0f); // Already intoxicated, now recovering

        uint32_t green_idx = cc::kMaxBrainSynapses;
        for (uint32_t s = 0; s < hunter.synapse_count; ++s) {
            if (hunter.synapses[s].src == cc::S_THREAT_G && hunter.synapses[s].dst == cc::H0) {
                green_idx = s;
                break;
            }
        }
        CC_CHECK(green_idx < hunter.synapse_count);
        const float w_green_0 = st.live_weights[green_idx];

        std::array<float, cc::kBrainSensorCount> green_s{};
        green_s[cc::S_ENERGY] = 0.70f;
        green_s[cc::S_HP] = 1.0f;
        green_s[cc::S_WATER_DEPTH] = 1.0f;
        green_s[cc::S_THREAT_DIST] = 0.8f;
        green_s[cc::S_THREAT_G] = 0.95f;
        cc::BrainDriveContext dctx{};
        dctx.energy_frac = 0.70f;
        dctx.hp_frac = 1.0f;
        dctx.toxin_norm = 1.0f;

        std::array<float, cc::kBrainOutputCount> out{};
        for (int t = 0; t < 20; ++t) {
            dctx.toxin_norm = std::max(0.0f, dctx.toxin_norm - 0.04f); // Recovering from old venom
            green_s[cc::S_TOXIN] = dctx.toxin_norm;
            cc::step_brain(hunter, green_s, dctx, 1.0f / 30.0f, st, out, nullptr, true);
        }
        // Weight on green must stay close to baseline (neither punished by static tox_now nor rewarded by decay!)
        CC_CHECK_NEAR(st.live_weights[green_idx], w_green_0, 0.05f);
    }
}

void test_end_to_end_physics_combat_taste_aversion_and_max_capacity() {
    // Part A: Real Simulation physics combat: AquaticHunter bites bright-red venomous prey -> learns aversion
    //         and retains learned weights across .ccworld save/reload!
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 2026ULL;
        cfg.num_threads = 1;
        cfg.max_entities = 32;
        cfg.initial_entities = 0;
        cfg.enable_ecology = true;
        cfg.enable_social = false;
        cfg.enable_micro_fauna = false;
        cfg.sea_level = 1.0f; // Deep ocean everywhere
        cfg.terrain_height_scale = 20.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.eye_vision_range = 160.0f;
        cfg.eye_half_fov = 1.25f;
        cc::Simulation sim(cfg);

        const auto pred_g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::AquaticHunter));

        // Build a bright-red venomous prey (Core + Venom segments)
        cc::BodyBlueprint venom_bp{};
        venom_bp.count = 3;
        venom_bp.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
        venom_bp.segments[0].length = 6.0f;
        venom_bp.segments[0].radius_x = 3.0f;
        venom_bp.segments[0].radius_y = 3.0f;
        for (int k = 1; k <= 2; ++k) {
            cc::SegmentGene vs{};
            vs.parent_idx = 0;
            vs.type = cc::OrganType::Venom;
            vs.attach_u = (k == 1) ? 0.0f : 1.0f;
            vs.length = 4.5f;
            vs.radius_x = 2.6f;
            vs.radius_y = 2.6f;
            vs.attach_yaw = (k == 1) ? cc::kPi : 0.0f;
            venom_bp.segments[k] = cc::sanitize_segment(vs, false);
        }
        venom_bp = cc::sanitize_blueprint(venom_bp);

        const float water_z = sim.fields().sea_level_z() - 10.0f;
        cc::EntitySpawnDesc dp{};
        dp.x = 200.0f;
        dp.y = 256.0f;
        dp.z = water_z;
        dp.yaw = 0.0f;
        dp.vx = 18.0f;
        dp.species_id = 1U;
        dp.use_blueprint = true;
        dp.blueprint = pred_g.blueprint;
        dp.use_brain = true;
        dp.brain = pred_g.brain;
        dp.traits = pred_g.traits;
        dp.traits.toxin_resistance = 0.05f;
        dp.use_traits_color = true;
        dp.initial_energy_ratio = 0.65f;
        dp.flags = cc::kEntityFlagAlive;
        const auto h_pred = sim.spawn_entity(dp);

        cc::EntitySpawnDesc dv{};
        dv.x = 216.0f;
        dv.y = 256.0f;
        dv.z = water_z;
        dv.yaw = cc::kPi;
        dv.species_id = 2U;
        dv.use_blueprint = true;
        dv.blueprint = venom_bp;
        dv.traits = cc::make_archetype_traits(0U);
        dv.traits.base_r = 0.98f;
        dv.traits.base_g = 0.05f;
        dv.traits.base_b = 0.05f;
        dv.use_traits_color = true;
        dv.initial_energy_ratio = 0.95f;
        dv.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        const auto h_venom = sim.spawn_entity(dv);
        CC_CHECK(h_pred.is_valid() && h_venom.is_valid());

        uint32_t red_h0_idx = cc::kMaxBrainSynapses;
        uint32_t red_h1_idx = cc::kMaxBrainSynapses;
        const uint32_t ip0 = sim.entities().resolve_dense(h_pred);
        for (uint32_t s = 0; s < sim.entities().brain[ip0].synapse_count; ++s) {
            const auto& sy = sim.entities().brain[ip0].synapses[s];
            if (sy.src == cc::S_THREAT_R && sy.dst == cc::H0) red_h0_idx = s;
            if (sy.src == cc::S_THREAT_R && sy.dst == cc::H1) red_h1_idx = s;
        }
        CC_CHECK(red_h0_idx < cc::kMaxBrainSynapses && red_h1_idx < cc::kMaxBrainSynapses);
        const float w_h0_init = sim.entities().brain_state[ip0].live_weights[red_h0_idx];
        const float w_h1_init = sim.entities().brain_state[ip0].live_weights[red_h1_idx];

        sim.step_n(20);

        const uint32_t ip1 = sim.entities().resolve_dense(h_pred);
        CC_CHECK(ip1 != cc::EntityHandle::kInvalidSlot);
        CC_CHECK(sim.entities().toxin_load[ip1] > 0.1f);
        const float w_h0_after = sim.entities().brain_state[ip1].live_weights[red_h0_idx];
        const float w_h1_after = sim.entities().brain_state[ip1].live_weights[red_h1_idx];
        CC_CHECK(w_h0_after < w_h0_init - 0.05f); // Learned to suppress hunting bright red!
        CC_CHECK(w_h1_after > w_h1_init + 0.05f); // Learned to excite aversion on bright red!

        // Save and reload .ccworld -> verify learned live weights persist identically
        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        const uint32_t ip_load = loaded->entities().resolve_dense(h_pred);
        CC_CHECK_EQ(loaded->entities().brain_state[ip_load].live_weights[red_h0_idx], w_h0_after);
        CC_CHECK_EQ(loaded->entities().brain_state[ip_load].live_weights[red_h1_idx], w_h1_after);
    }

    // Part B: Exact max-capacity BrainGenome (synapse_count == 192, active_hidden == 20)
    //         through mutate_brain, crossover_brains, and .ccgenome persistence!
    {
        cc::BrainGenome full_a{};
        cc::BrainGenome full_b{};
        full_a.active_hidden = cc::kMaxActiveHidden;
        full_b.active_hidden = cc::kMaxActiveHidden;
        uint32_t idx = 0;
        for (uint32_t src = 0; src < 16U && idx < cc::kMaxBrainSynapses; ++src) {
            for (uint32_t dst_off = 0; dst_off < 12U && idx < cc::kMaxBrainSynapses; ++dst_off) {
                full_a.synapses[idx] = cc::BrainSynapse{
                    static_cast<uint8_t>(src),
                    static_cast<uint8_t>(cc::kBrainHiddenBase + dst_off),
                    cc::brain_encode_weight(0.5f),
                    cc::brain_encode_plastic(0.15f),
                    cc::make_synapse_flags(true, cc::PlasticityRule::Hebbian)
                };
                full_b.synapses[idx] = cc::BrainSynapse{
                    static_cast<uint8_t>(src + 20U),
                    static_cast<uint8_t>(cc::kBrainHiddenBase + dst_off),
                    cc::brain_encode_weight(-0.4f),
                    cc::brain_encode_plastic(-0.10f),
                    cc::make_synapse_flags(true, cc::PlasticityRule::ModulatedOnly)
                };
                ++idx;
            }
        }
        full_a.synapse_count = static_cast<uint16_t>(idx);
        full_b.synapse_count = static_cast<uint16_t>(idx);
        cc::sanitize_brain(full_a);
        cc::sanitize_brain(full_b);
        CC_CHECK_EQ(full_a.synapse_count, cc::kMaxBrainSynapses);
        CC_CHECK_EQ(full_b.synapse_count, cc::kMaxBrainSynapses);

        cc::Rng rng(77777ULL);
        cc::BrainGenome crossed = cc::crossover_brains(full_a, full_b, rng);
        CC_CHECK(crossed.synapse_count >= 1U && crossed.synapse_count <= cc::kMaxBrainSynapses);
        (void)cc::mutate_brain(full_a, rng, 0.50f);
        CC_CHECK(full_a.synapse_count <= cc::kMaxBrainSynapses);

        cc::GenomeFileData gd{};
        gd.genome = cc::make_archetype_genome(0U);
        gd.genome.brain = full_b;
        gd.species_id = 9U;
        gd.generation = 42U;
        gd.name = "MaxCapCTRNN";
        const auto gbytes = cc::serialize_genome(gd);
        cc::GenomeFileData gout{};
        std::string gerr;
        CC_CHECK(cc::deserialize_genome(gbytes.data(), gbytes.size(), gout, &gerr));
        CC_CHECK(gout.genome.brain == full_b);
    }
}

void test_debug_inspector_spatial_and_microfauna_parity() {
    // Part A: Dead entity despawned in Phase 2E with enable_social = false must NOT remain
    //         as a ghost target in spatial_hash_ during live evaluate_entity_brain_debug()!
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 6061ULL;
        cfg.num_threads = 1;
        cfg.max_entities = 32;
        cfg.initial_entities = 0;
        cfg.enable_ecology = true;
        cfg.enable_social = false;
        cfg.enable_micro_fauna = false;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 2.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.eye_vision_range = 160.0f;
        cfg.eye_half_fov = 1.15f;
        cc::Simulation sim(cfg);

        const auto grazer_g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
        const auto pred_g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::RaptorialPredator));

        auto make_desc = [&](float x, float y, uint32_t sp, const cc::Genome& g) {
            cc::EntitySpawnDesc d{};
            d.x = x;
            d.y = y;
            d.z = sim.fields().sample_height(x, y) + 6.0f;
            d.yaw = 0.0f;
            d.species_id = sp;
            d.use_blueprint = true;
            d.blueprint = g.blueprint;
            d.use_brain = true;
            d.brain = g.brain;
            d.traits = g.traits;
            d.traits.base_r = 0.95f;
            d.traits.base_g = 0.10f;
            d.traits.base_b = 0.10f;
            d.use_traits_color = true;
            d.initial_energy_ratio = 0.85f;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            return d;
        };

        const auto h_obs = sim.spawn_entity(make_desc(120.0f, 256.0f, 1U, grazer_g));
        const auto h_dying = sim.spawn_entity(make_desc(168.0f, 256.0f, 2U, pred_g));
        CC_CHECK(h_obs.is_valid() && h_dying.is_valid());

        // Mark h_dying with zero Core HP so Phase 2D/2E despawns it on the single step().
        const uint32_t id_0 = sim.entities().resolve_dense(h_dying);
        sim.entities_mut().hp[id_0] = 0.0f;
        sim.entities_mut().body[id_0].segment_hp[0] = 0.0f;
        sim.entities_mut().body[id_0].total_hp = 0.0f;
        sim.entities_mut().flags[id_0] |= cc::kEntityFlagPendingDeath;

        sim.step();

        CC_CHECK(sim.entities().is_alive(h_obs));
        CC_CHECK(!sim.entities().is_alive(h_dying));
        CC_CHECK_EQ(sim.entities().count(), 1U);
        CC_CHECK_EQ(sim.spatial_hash().indexed_count(), sim.entities().count());

        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);

        cc::BrainDebugState dbg_live{}, dbg_load{};
        CC_CHECK(sim.evaluate_entity_brain_debug(sim.entities().resolve_dense(h_obs), dbg_live));
        CC_CHECK(loaded->evaluate_entity_brain_debug(loaded->entities().resolve_dense(h_obs), dbg_load));
        CC_CHECK_NEAR(dbg_live.nodes[cc::S_THREAT_DIST], 0.0f, 1e-6f);
        for (size_t k = 0; k < cc::kBrainTotalNodes; ++k) {
            CC_CHECK_EQ(dbg_live.nodes[k], dbg_load.nodes[k]);
        }
    }

    // Part B: MicroFauna spatial grid must be rebuilt after phase2_commit (no ghost despawned
    //         micro-fauna in live debug inspection), and spores must skip micro-fauna sensing
    //         in evaluate_entity_brain_debug() just like phase1_parallel_compute().
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 6062ULL;
        cfg.num_threads = 1;
        cfg.max_entities = 32;
        cfg.initial_entities = 0;
        cfg.enable_ecology = true;
        cfg.enable_social = false;
        cfg.enable_micro_fauna = true;
        cfg.initial_micro_fauna = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 2.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.sensor_radius = 80.0f;
        cc::Simulation sim(cfg);
        sim.micro_fauna_mut().clear();

        const auto grazer_g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
        auto spawn_ent = [&](float x, float y, uint8_t extra_flags) {
            cc::EntitySpawnDesc d{};
            d.x = x;
            d.y = y;
            d.z = sim.fields().sample_height(x, y) + 4.0f;
            d.yaw = 0.0f;
            d.species_id = 1U;
            d.use_blueprint = true;
            d.blueprint = grazer_g.blueprint;
            d.use_brain = true;
            d.brain = grazer_g.brain;
            d.traits = grazer_g.traits;
            d.initial_energy_ratio = 0.85f;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl | extra_flags);
            return sim.spawn_entity(d);
        };

        const auto h_norm = spawn_ent(200.0f, 200.0f, 0U);
        const auto h_spore = spawn_ent(205.0f, 200.0f, cc::kEntityFlagSpore);
        CC_CHECK(h_norm.is_valid() && h_spore.is_valid());

        // Spawn two beetles: one healthy far away (keeps micro_pool_.count() > 0) and one dying right beside h_norm!
        const float hz_near = sim.fields().sample_height(215.0f, 200.0f) + 0.6f;
        const float hz_far = sim.fields().sample_height(460.0f, 460.0f) + 0.6f;
        CC_CHECK(sim.micro_fauna_mut().spawn(
            cc::MicroGuild::GroundBeetle, 460.0f, 460.0f, hz_far, 0.0f,
            cc::MicroFaunaPool::kInitialBiomass, 1.0f, 0.0f
        ));
        CC_CHECK(sim.micro_fauna_mut().spawn(
            cc::MicroGuild::GroundBeetle, 215.0f, 200.0f, hz_near, 0.0f,
            cc::MicroFaunaPool::kInitialBiomass, 1.0f, 0.0f
        ));
        // First verify spore skips micro-fauna sensing even while the nearby beetle is alive!
        sim.micro_fauna_mut().rebuild_spatial_grid(cfg);
        {
            cc::BrainDebugState dbg_n{}, dbg_s{};
            CC_CHECK(sim.evaluate_entity_brain_debug(sim.entities().resolve_dense(h_norm), dbg_n));
            CC_CHECK(sim.evaluate_entity_brain_debug(sim.entities().resolve_dense(h_spore), dbg_s));
            CC_CHECK(dbg_n.nodes[cc::S_MICRO_DIST] > 0.50f);
            CC_CHECK_NEAR(dbg_s.nodes[cc::S_MICRO_DIST], 0.0f, 1e-6f);
            CC_CHECK_NEAR(dbg_s.nodes[cc::S_MICRO_ANG], 0.0f, 1e-6f);
        }

        // Now expire the nearby beetle (index 1) during step()'s micro_pool_.phase2_commit().
        sim.micro_fauna_mut().age_ticks[1] = cc::MicroFaunaPool::kMaxAgeTicks - 1U;
        sim.step();
        CC_CHECK_EQ(sim.micro_fauna().count(), 1U);

        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);

        cc::BrainDebugState dbg_live{}, dbg_load{};
        CC_CHECK(sim.evaluate_entity_brain_debug(sim.entities().resolve_dense(h_norm), dbg_live));
        CC_CHECK(loaded->evaluate_entity_brain_debug(loaded->entities().resolve_dense(h_norm), dbg_load));
        // Nearby beetle despawned; only the far beetle at (460,460) remains (out of 80-unit sensor_radius).
        CC_CHECK_NEAR(dbg_live.nodes[cc::S_MICRO_DIST], 0.0f, 1e-6f);
        for (size_t k = 0; k < cc::kBrainTotalNodes; ++k) {
            CC_CHECK_EQ(dbg_live.nodes[k], dbg_load.nodes[k]);
        }
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_encoding_sanitization_and_node_names);
    CC_RUN_TEST(test_ctrnn_leaky_integration_and_persistence);
    CC_RUN_TEST(test_homeostatic_drives);
    CC_RUN_TEST(test_hebbian_taste_aversion_learning);
    CC_RUN_TEST(test_nan_safety_and_all_14_archetypes);
    CC_RUN_TEST(test_brain_mutation_crossover_and_distance);
    CC_RUN_TEST(test_three_slot_vision_predator_visible_despite_closer_kin_and_rock);
    CC_RUN_TEST(test_acoustic_stealth_and_medium_attenuation);
    CC_RUN_TEST(test_all_archetype_habitat_behaviors);
    CC_RUN_TEST(test_inactive_hidden_plasticity_and_toxin_recovery);
    CC_RUN_TEST(test_end_to_end_physics_combat_taste_aversion_and_max_capacity);
    CC_RUN_TEST(test_debug_inspector_spatial_and_microfauna_parity);
    return cc_test::summary("test_brain");
}
