#include "test_framework.hpp"

#include "cc/persistence.hpp"
#include "cc/protocol.hpp"
#include "cc/simulation.hpp"

#include <cmath>
#include <string>

namespace {

cc::WorldConfig make_social_test_world(uint64_t seed = 7777ULL) {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Toroidal;
    cfg.seed = seed;
    cfg.num_threads = 2;
    cfg.max_entities = 256;
    cfg.initial_entities = 0;
    cfg.map_preset = cc::MapPreset::Archipelago;
    cfg.sea_level = 0.0f; // Flat land-friendly arena for deterministic placement
    cfg.terrain_height_scale = 8.0f;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 2.0f;
    cfg.current_strength = 0.0f;
    cfg.flow_drag = 0.0f;
    cfg.basal_energy_burn = 0.04f;
    cfg.enable_social = true;
    cfg.social_radius = 120.0f;
    cfg.social_update_interval_ticks = 5;
    cfg.dt = 1.0f / 60.0f;
    return cfg;
}

void test_herd_formation_and_alarm_propagation() {
    auto cfg = make_social_test_world(101ULL);
    cc::Simulation sim(cfg);

    const auto g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
    std::vector<cc::EntityHandle> handles;
    for (int i = 0; i < 6; ++i) {
        cc::EntitySpawnDesc d{};
        d.x = 220.0f + static_cast<float>(i % 3) * 18.0f;
        d.y = 220.0f + static_cast<float>(i / 3) * 18.0f;
        d.z = sim.fields().sample_height(d.x, d.y) + 6.0f;
        d.species_id = 6U;
        d.use_blueprint = true;
        d.blueprint = g.blueprint;
        d.use_brain = true;
        d.brain = g.brain;
        d.traits = g.traits;
        d.use_traits_color = true;
        d.initial_energy_ratio = 0.75f;
        d.sex = (i % 2 == 0) ? cc::BiologicalSex::Male : cc::BiologicalSex::Female;
        handles.push_back(sim.spawn_entity(d));
    }

    sim.step_n(10);

    const auto& pool = sim.entities();
    uint32_t grouped = 0;
    uint32_t alphas = 0;
    uint32_t common_gid = 0;
    for (auto h : handles) {
        const uint32_t idx = pool.resolve_dense(h);
        CC_CHECK(idx != cc::EntityHandle::kInvalidSlot);
        if (pool.group_id[idx] != 0U) {
            ++grouped;
            if (common_gid == 0U) common_gid = pool.group_id[idx];
            CC_CHECK_EQ(pool.group_id[idx], common_gid);
            CC_CHECK(pool.group_size_cached[idx] >= 2U);
        }
        if (pool.social_role[idx] == cc::SocialRole::Alpha) {
            ++alphas;
            CC_CHECK(pool.sex[idx] == cc::BiologicalSex::Male);
        }
    }
    CC_CHECK_EQ(grouped, 6U);
    CC_CHECK_EQ(alphas, 1U);

    // Spike alarm on one herd member and verify alarm propagates to nearby groupmates!
    const uint32_t first_idx = pool.resolve_dense(handles[0]);
    sim.entities_mut().alarm_level[first_idx] = 1.0f;
    sim.step_n(2);

    uint32_t alarmed_others = 0;
    for (size_t k = 1; k < handles.size(); ++k) {
        const uint32_t idx = sim.entities().resolve_dense(handles[k]);
        if (idx != cc::EntityHandle::kInvalidSlot && sim.entities().alarm_level[idx] > 0.25f) {
            ++alarmed_others;
        }
    }
    CC_CHECK(alarmed_others >= 3U);

    const auto st = sim.compute_stats();
    CC_CHECK(st.active_groups >= 1U);
    CC_CHECK_EQ(st.grouped_entities, 6U);
    CC_CHECK_EQ(st.alpha_entities, 1U);
}

void test_alpha_election_dominance_sparring_and_mating_priority() {
    // Part A: Ritualized non-lethal dominance sparring and Alpha crown transfer
    {
        auto cfg = make_social_test_world(202ULL);
        cfg.dominance_cooldown_ticks = 120;
        cc::Simulation sim(cfg);

        const auto weak_g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
        cc::Genome strong_g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::RaptorialPredator));
        strong_g.traits.dominance_drive = 0.95f;
        strong_g.traits.sociability = 0.85f;
        strong_g.traits.sexual_dimorphism = 0.80f;

        cc::EntitySpawnDesc d_weak{};
        d_weak.x = 250.0f;
        d_weak.y = 250.0f;
        d_weak.z = sim.fields().sample_height(d_weak.x, d_weak.y) + 6.0f;
        d_weak.species_id = 10U;
        d_weak.use_blueprint = true;
        d_weak.blueprint = weak_g.blueprint;
        d_weak.traits = weak_g.traits;
        d_weak.traits.dominance_drive = 0.85f;
        d_weak.traits.sociability = 0.85f;
        d_weak.initial_energy_ratio = 0.85f;
        d_weak.sex = cc::BiologicalSex::Male;
        d_weak.group_id = 42U;
        d_weak.social_role = cc::SocialRole::Alpha;
        d_weak.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);

        cc::EntitySpawnDesc d_strong{};
        d_strong.x = 256.0f; // Directly overlapping weak Alpha
        d_strong.y = 250.0f;
        d_strong.z = sim.fields().sample_height(d_strong.x, d_strong.y) + 6.0f;
        d_strong.vx = -20.0f;
        d_strong.species_id = 10U;
        d_strong.use_blueprint = true;
        d_strong.blueprint = strong_g.blueprint;
        d_strong.traits = strong_g.traits;
        d_strong.initial_energy_ratio = 0.85f;
        d_strong.sex = cc::BiologicalSex::Male;
        d_strong.group_id = 42U;
        d_strong.social_role = cc::SocialRole::Follower;
        d_strong.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);

        const auto h_weak = sim.spawn_entity(d_weak);
        const auto h_strong = sim.spawn_entity(d_strong);

        auto& pool = sim.entities_mut();
        const uint32_t iw = pool.resolve_dense(h_weak);
        const uint32_t is = pool.resolve_dense(h_strong);
        pool.actuators[iw].dominance_act = 0.9f;
        pool.actuators[is].dominance_act = 0.9f;
        pool.group_alpha[iw] = h_weak;
        pool.group_alpha[is] = h_weak;

        sim.step();

        const auto st = sim.compute_stats();
        CC_CHECK(st.total_dominance_contests >= 1ULL);
        CC_CHECK(sim.entities().is_alive(h_weak));
        CC_CHECK(sim.entities().is_alive(h_strong));
        const uint32_t iw2 = sim.entities().resolve_dense(h_weak);
        const uint32_t is2 = sim.entities().resolve_dense(h_strong);
        // Strictly non-lethal: both remain well above 30% HP!
        CC_CHECK(sim.entities().hp[iw2] >= 0.30f * sim.entities().max_hp[iw2]);
        CC_CHECK(sim.entities().hp[is2] >= 0.30f * sim.entities().max_hp[is2]);
        // Stronger challenger wins the bout and claims the Alpha crown!
        CC_CHECK(sim.entities().dominance_wins[is2] >= 1U);
        CC_CHECK(sim.entities().social_role[is2] == cc::SocialRole::Alpha);
        CC_CHECK(sim.entities().social_role[iw2] != cc::SocialRole::Alpha);
    }

    // Part B: Biological sex compatibility (Male+Male cannot mate; Male+Female can mate)
    {
        auto cfg = make_social_test_world(203ULL);
        cfg.repro_min_age_ticks = 0;
        cfg.repro_cooldown_ticks = 60;
        cfg.sexual_energy_cost_scale = 0.60f;
        cc::Simulation sim(cfg);

        const auto g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
        auto spawn_mating = [&](float x, cc::BiologicalSex sx) {
            cc::EntitySpawnDesc d{};
            d.x = x;
            d.y = 250.0f;
            d.z = sim.fields().sample_height(d.x, d.y) + 6.0f;
            d.species_id = 6U;
            d.use_blueprint = true;
            d.blueprint = g.blueprint;
            d.traits = g.traits;
            d.traits.repro_energy_ratio = 0.70f;
            d.initial_energy_ratio = 0.90f;
            d.sex = sx;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            const auto h = sim.spawn_entity(d);
            sim.entities_mut().actuators[sim.entities().resolve_dense(h)].want_reproduce_sexual = true;
            return h;
        };

        // Two Males touching -> must NOT mate!
        (void)spawn_mating(250.0f, cc::BiologicalSex::Male);
        (void)spawn_mating(254.0f, cc::BiologicalSex::Male);
        sim.step();
        CC_CHECK_EQ(sim.compute_stats().total_sexual_births, 0ULL);

        // Now add a Female touching -> Male + Female mates!
        (void)spawn_mating(252.0f, cc::BiologicalSex::Female);
        sim.step();
        CC_CHECK(sim.compute_stats().total_sexual_births >= 1ULL);
    }
}

void test_pack_hunting_flanking_synergy_and_friendly_fire_shield() {
    auto make_pred_bp = []() {
        cc::BodyBlueprint bp{};
        bp.count = 2;
        bp.segments[0].parent_idx = -1;
        bp.segments[0].type = cc::OrganType::Core;
        bp.segments[0].length = 5.0f;
        bp.segments[0].radius_x = 2.0f;
        bp.segments[0].radius_y = 2.0f;
        bp.segments[1].parent_idx = 0;
        bp.segments[1].type = cc::OrganType::Spike;
        bp.segments[1].attach_u = 1.0f;
        bp.segments[1].length = 4.5f;
        bp.segments[1].radius_x = 1.8f;
        bp.segments[1].radius_y = 1.8f;
        return cc::sanitize_blueprint(bp);
    };

    // Part A: Groupmate & Kin friendly-fire protection (0 damage!)
    {
        auto cfg = make_social_test_world(301ULL);
        cc::Simulation sim(cfg);
        const auto bp = make_pred_bp();

        auto spawn_mate = [&](float x, float yaw, uint32_t gid, uint32_t fid) {
            cc::EntitySpawnDesc d{};
            d.x = x;
            d.y = 250.0f;
            d.z = sim.fields().sample_height(d.x, d.y) + 4.0f;
            d.yaw = yaw;
            d.vx = std::cos(yaw) * 25.0f;
            d.species_id = 7U;
            d.use_blueprint = true;
            d.blueprint = bp;
            d.traits.sociability = 0.80f;
            d.traits.pack_coordination = 0.90f;
            d.traits.diet = 0.95f;
            d.initial_energy_ratio = 0.85f;
            d.group_id = gid;
            d.family_id = fid;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            return sim.spawn_entity(d);
        };

        const auto h1 = spawn_mate(250.0f, 0.0f, 77U, 0U);
        const auto h2 = spawn_mate(256.0f, cc::kPi, 77U, 0U);
        const float hp1_before = sim.entities().hp[sim.entities().resolve_dense(h1)];
        const float hp2_before = sim.entities().hp[sim.entities().resolve_dense(h2)];
        sim.step();
        CC_CHECK_NEAR(sim.entities().hp[sim.entities().resolve_dense(h1)], hp1_before, 1e-4f);
        CC_CHECK_NEAR(sim.entities().hp[sim.entities().resolve_dense(h2)], hp2_before, 1e-4f);
    }

    // Part B: Pack flanking damage synergy strictly exceeds solo attacker damage!
    auto run_attack_trial = [&](bool with_packmates) -> float {
        auto cfg = make_social_test_world(302ULL);
        cc::Simulation sim(cfg);
        const auto bp = make_pred_bp();

        // High-HP target prey
        cc::EntitySpawnDesc d_prey{};
        d_prey.x = 260.0f;
        d_prey.y = 250.0f;
        d_prey.z = sim.fields().sample_height(d_prey.x, d_prey.y) + 4.0f;
        d_prey.species_id = 2U;
        d_prey.use_blueprint = false;
        d_prey.radius = 4.0f;
        d_prey.mass = 8.0f;
        d_prey.hp = 100.0f;
        d_prey.max_hp = 100.0f;
        d_prey.energy = 80.0f;
        d_prey.max_energy = 100.0f;
        d_prey.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        const auto h_prey = sim.spawn_entity(d_prey);

        // Primary attacker colliding from -X
        cc::EntitySpawnDesc d_att{};
        d_att.x = 252.0f;
        d_att.y = 250.0f;
        d_att.z = sim.fields().sample_height(d_att.x, d_att.y) + 4.0f;
        d_att.yaw = 0.0f;
        d_att.vx = 20.0f;
        d_att.species_id = 7U;
        d_att.use_blueprint = true;
        d_att.blueprint = bp;
        d_att.traits.diet = 0.95f;
        d_att.traits.sociability = 0.80f;
        d_att.traits.pack_coordination = 0.90f;
        d_att.group_id = 99U;
        d_att.initial_energy_ratio = 0.85f;
        d_att.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        const auto h_att = sim.spawn_entity(d_att);

        if (with_packmates) {
            // Two flanking packmates within 2.8 * (r_def + r_mate) NOT physically colliding with prey
            // so we isolate the pure flanking multiplier bonus on the primary attacker's hit!
            for (int k = 0; k < 2; ++k) {
                cc::EntitySpawnDesc d_mate = d_att;
                d_mate.x = 276.0f; // Rear/opposite side of prey!
                d_mate.y = (k == 0) ? 242.0f : 258.0f;
                d_mate.vx = 0.0f;
                (void)sim.spawn_entity(d_mate);
            }
        }

        const float hp_before = sim.entities().hp[sim.entities().resolve_dense(h_prey)];
        sim.step();
        const float hp_after = sim.entities().hp[sim.entities().resolve_dense(h_prey)];

        // Primary attacker must tag pack_target on hit!
        const uint32_t att_idx = sim.entities().resolve_dense(h_att);
        CC_CHECK(sim.entities().pack_target[att_idx] == h_prey);
        CC_CHECK(sim.entities().pack_target_timer[att_idx] > 0U);
        return hp_before - hp_after;
    };

    const float solo_dmg = run_attack_trial(false);
    const float pack_dmg = run_attack_trial(true);
    CC_CHECK(solo_dmg > 0.5f);
    CC_CHECK(pack_dmg > solo_dmg * 1.30f);
}

void test_families_parental_care_matter_conservation_and_maturation() {
    auto cfg = make_social_test_world(404ULL);
    cfg.repro_min_age_ticks = 2;
    cfg.repro_cooldown_ticks = 60;
    cfg.juvenile_bond_max_age_ticks = 40;
    cfg.parental_feed_rate = 4.0f;
    cfg.parental_biomass_feed_rate = 0.25f;
    cc::Simulation sim(cfg);

    const auto g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
    cc::EntitySpawnDesc dp{};
    dp.x = 250.0f;
    dp.y = 250.0f;
    dp.z = sim.fields().sample_height(dp.x, dp.y) + 6.0f;
    dp.species_id = 6U;
    dp.use_blueprint = true;
    dp.blueprint = g.blueprint;
    dp.traits = g.traits;
    dp.traits.parental_care = 0.95f;
    dp.traits.repro_energy_ratio = 0.50f;
    dp.traits.mating_preference = 0.10f;
    dp.initial_energy_ratio = 0.95f;
    dp.biomass = 6.0f;
    dp.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);

    const auto h_par = sim.spawn_entity(dp);
    {
        auto& pool = sim.entities_mut();
        const uint32_t pi = pool.resolve_dense(h_par);
        pool.actuators[pi].want_reproduce_asexual = true;
        pool.actuators[pi].share_care = 1.0f;
    }

    const double matter_start = sim.compute_stats().total_matter;
    sim.step_n(3);
    CC_CHECK_EQ(sim.entities().count(), 2U);

    // Find newborn juvenile and verify family bond
    uint32_t juv_idx = cc::EntityHandle::kInvalidSlot;
    const uint32_t par_idx = sim.entities().resolve_dense(h_par);
    for (uint32_t i = 0; i < sim.entities().count(); ++i) {
        if (i != par_idx) {
            juv_idx = i;
            break;
        }
    }
    CC_CHECK(juv_idx != cc::EntityHandle::kInvalidSlot);
    const auto h_juv = sim.entities().handle_at(juv_idx);
    CC_CHECK(sim.entities().family_id[juv_idx] != 0U);
    CC_CHECK_EQ(sim.entities().family_id[juv_idx], sim.entities().family_id[par_idx]);
    CC_CHECK(sim.entities().family_parent[juv_idx] == h_par);
    CC_CHECK(sim.entities().social_role[juv_idx] == cc::SocialRole::Juvenile);

    // Make juvenile hungry and place right beside parent with surplus energy & biomass
    {
        auto& pool = sim.entities_mut();
        pool.energy[juv_idx] = 0.25f * pool.max_energy[juv_idx];
        pool.energy[par_idx] = 0.92f * pool.max_energy[par_idx];
        pool.x[juv_idx] = pool.x[par_idx] + 4.0f;
        pool.y[juv_idx] = pool.y[par_idx];
        pool.actuators[par_idx].want_reproduce_asexual = false;
        pool.actuators[par_idx].share_care = 1.0f;
    }
    const float juv_e_before = sim.entities().energy[juv_idx];
    const float juv_b_before = sim.entities().biomass[juv_idx];
    const double matter_before_feed = sim.compute_stats().total_matter;

    sim.step_n(12);

    const uint32_t ji2 = sim.entities().resolve_dense(h_juv);
    CC_CHECK(ji2 != cc::EntityHandle::kInvalidSlot);
    CC_CHECK(sim.compute_stats().total_parental_feeds >= 1ULL);
    CC_CHECK(sim.entities().energy[ji2] > juv_e_before);
    CC_CHECK(sim.entities().biomass[ji2] > juv_b_before);

    // Exact closed-system total matter conservation across birth + parental feeding!
    const double matter_after_feed = sim.compute_stats().total_matter;
    CC_CHECK_NEAR(matter_after_feed, matter_before_feed, 1e-3);
    CC_CHECK_NEAR(matter_after_feed, matter_start, 1e-3);

    // Advance past juvenile_bond_max_age_ticks (40) -> juvenile matures & clears family_parent!
    sim.step_n(35);
    const uint32_t ji3 = sim.entities().resolve_dense(h_juv);
    CC_CHECK(ji3 != cc::EntityHandle::kInvalidSlot);
    CC_CHECK(sim.entities().social_role[ji3] != cc::SocialRole::Juvenile);
    CC_CHECK(!sim.entities().family_parent[ji3].is_valid());
}

void test_social_determinism_and_v1_persistence_continuation() {
    cc::WorldConfig cfg1{};
    cfg1.world_width = 768.0f;
    cfg1.world_height = 768.0f;
    cfg1.grid_width = 32;
    cfg1.grid_height = 32;
    cfg1.spatial_cell_size = 32.0f;
    cfg1.topology = cc::Topology::Bounded;
    cfg1.map_preset = cc::MapPreset::Archipelago;
    cfg1.start_origin = cc::StartOrigin::MultiHabitat;
    cfg1.seed = 90909ULL;
    cfg1.max_entities = 256;
    cfg1.initial_entities = 80;
    cfg1.enable_social = true;
    cfg1.determinism_mode = cc::DeterminismMode::StrictBitwise;
    cfg1.num_threads = 1;

    cc::WorldConfig cfg4 = cfg1;
    cfg4.num_threads = 4;

    cc::Simulation sim1(cfg1);
    cc::Simulation sim4(cfg4);
    CC_CHECK_EQ(sim1.compute_state_hash(), sim4.compute_state_hash());

    sim1.step_n(60);
    sim4.step_n(60);
    CC_CHECK_EQ(sim1.compute_state_hash(), sim4.compute_state_hash());

    // Confirm active socialization occurred naturally in the multi-habitat world
    const auto st = sim1.compute_stats();
    CC_CHECK(st.active_groups >= 1U);
    CC_CHECK(st.grouped_entities >= 2U);
    CC_CHECK(st.sex_male > 0U && st.sex_female > 0U);

    // Verify .ccworld v1 save/reload bitwise continuation
    const auto world_bytes = cc::serialize_world(sim1);
    std::string err;
    auto reloaded = cc::deserialize_world(world_bytes.data(), world_bytes.size(), &err, 2U);
    CC_CHECK(reloaded != nullptr);
    CC_CHECK_EQ(reloaded->compute_state_hash(), sim1.compute_state_hash());

    sim1.step_n(30);
    reloaded->step_n(30);
    CC_CHECK_EQ(reloaded->compute_state_hash(), sim1.compute_state_hash());

    // Verify .ccgenome v1 roundtrip preserves all 5 social traits
    cc::GenomeFileData gd{};
    gd.name = "alpha_raptor";
    gd.species_id = 7U;
    gd.generation = 4U;
    gd.genome = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::RaptorialPredator));
    const auto gbytes = cc::serialize_genome(gd);
    cc::GenomeFileData gd_out{};
    CC_CHECK(cc::deserialize_genome(gbytes.data(), gbytes.size(), gd_out, &err));
    CC_CHECK_NEAR(gd_out.genome.traits.sociability, gd.genome.traits.sociability, 1e-6f);
    CC_CHECK_NEAR(gd_out.genome.traits.dominance_drive, gd.genome.traits.dominance_drive, 1e-6f);
    CC_CHECK_NEAR(gd_out.genome.traits.parental_care, gd.genome.traits.parental_care, 1e-6f);
    CC_CHECK_NEAR(gd_out.genome.traits.pack_coordination, gd.genome.traits.pack_coordination, 1e-6f);
    CC_CHECK_NEAR(gd_out.genome.traits.sexual_dimorphism, gd.genome.traits.sexual_dimorphism, 1e-6f);
}

} // namespace

int main() {
    CC_RUN_TEST(test_herd_formation_and_alarm_propagation);
    CC_RUN_TEST(test_alpha_election_dominance_sparring_and_mating_priority);
    CC_RUN_TEST(test_pack_hunting_flanking_synergy_and_friendly_fire_shield);
    CC_RUN_TEST(test_families_parental_care_matter_conservation_and_maturation);
    CC_RUN_TEST(test_social_determinism_and_v1_persistence_continuation);
    return cc_test::summary("test_social");
}
