#include "test_framework.hpp"

#include "cc/genetics.hpp"
#include "cc/simulation.hpp"

#include <cmath>
#include <vector>

namespace {

cc::Genome make_archetype_genome(int idx) {
    switch (idx) {
        case 0:
            return cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::KelpAutotroph));
        case 1:
            return cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::AquaticGrazer));
        default:
            return cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::AquaticHunter));
    }
}

cc::WorldConfig make_calm_world() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Toroidal;
    cfg.seed = 2026ULL;
    cfg.num_threads = 2;
    cfg.max_entities = 512;
    cfg.initial_entities = 0;
    cfg.rock_threshold = 2.0f; // Open water
    cfg.current_strength = 0.0f;
    cfg.flow_drag = 0.0f;
    cfg.basal_energy_burn = 0.05f;
    cfg.dt = 1.0f / 60.0f;
    return cfg;
}

void test_genetic_distance_properties() {
    const cc::Genome aut = make_archetype_genome(0);
    const cc::Genome prd = make_archetype_genome(2);

    // Exact identity = 0 and exact symmetry across ALL 8 multi-habitat archetypes!
    for (uint32_t a = 0; a < cc::kArchetypeCount; ++a) {
        const cc::Genome ga = cc::make_archetype_genome(a);
        CC_CHECK_NEAR(cc::compute_genome_distance(ga, ga), 0.0f, 1e-6f);
        for (uint32_t b = a + 1U; b < cc::kArchetypeCount; ++b) {
            const cc::Genome gb = cc::make_archetype_genome(b);
            const float dab = cc::compute_genome_distance(ga, gb);
            const float dba = cc::compute_genome_distance(gb, ga);
            CC_CHECK_NEAR(dab, dba, 1e-6f);
            CC_CHECK(dab > 0.15f);
        }
    }

    // Distinct archetypes have substantial genetic distance (> default speciation threshold 0.28)
    const float d_aut_prd = cc::compute_genome_distance(aut, prd);
    CC_CHECK(d_aut_prd > 0.35f);

    // Aquatic vs terrestrial trait divergence produces positive traits distance.
    cc::Genome hab_shift = aut;
    hab_shift.traits.aquatic_terrestrial = 0.95f;
    CC_CHECK(cc::compute_traits_distance(aut.traits, hab_shift.traits) > 0.10f);

    // Small single-trait tweak produces tiny distance
    cc::Genome aut_near = aut;
    aut_near.traits.diet = 0.05f;
    const float d_near = cc::compute_genome_distance(aut, aut_near);
    CC_CHECK(d_near > 0.0f && d_near < 0.05f);

    // Brains differing ONLY in synapse plasticity must have strictly positive symmetric distance!
    cc::BrainGenome pa{}, pb{};
    pa.synapse_count = 1;
    pb.synapse_count = 1;
    pa.synapses[0] = cc::BrainSynapse{cc::S_THREAT_R, cc::H0, cc::brain_encode_weight(1.0f), 0, cc::make_synapse_flags(true)};
    pb.synapses[0] = cc::BrainSynapse{cc::S_THREAT_R, cc::H0, cc::brain_encode_weight(1.0f), 80, cc::make_synapse_flags(true)};
    CC_CHECK(cc::compute_brain_distance(pa, pb) > 0.01f);
    CC_CHECK_NEAR(cc::compute_brain_distance(pa, pb), cc::compute_brain_distance(pb, pa), 1e-6f);
}

void test_mutation_and_crossover_invariants() {
    cc::Rng rng(424242ULL);
    cc::Genome g = make_archetype_genome(1);

    // Zero mutation rate makes zero changes.
    cc::Genome copy = g;
    const uint32_t m0 = cc::mutate_genome(copy, rng, 0.0f);
    CC_CHECK_EQ(m0, 0U);
    CC_CHECK_NEAR(cc::compute_genome_distance(g, copy), 0.0f, 1e-6f);

    // Stress-test 300 sequential mutations with high rate: tree & bilateral invariants ALWAYS hold!
    uint32_t total_muts = 0;
    bool saw_hab_change = false;
    bool saw_size_change = false;
    const float orig_hab = g.traits.aquatic_terrestrial;
    const uint8_t orig_cnt = g.blueprint.count;
    for (int step = 0; step < 300; ++step) {
        total_muts += cc::mutate_genome(g, rng, 2.5f);
        CC_CHECK(g.blueprint.count >= 1U && g.blueprint.count <= cc::kMaxBodySegments);
        CC_CHECK_EQ(g.blueprint.segments[0].parent_idx, -1);
        CC_CHECK(g.blueprint.segments[0].type == cc::OrganType::Core);
        for (uint32_t k = 1; k < g.blueprint.count; ++k) {
            const auto& seg = g.blueprint.segments[k];
            CC_CHECK(seg.parent_idx >= 0 && static_cast<uint32_t>(seg.parent_idx) < k);
            CC_CHECK(seg.type != cc::OrganType::Core);
            CC_CHECK(std::isfinite(seg.length) && seg.length >= cc::kSegLengthMin && seg.length <= cc::kSegLengthMax);
            CC_CHECK(std::isfinite(seg.radius_x) && seg.radius_x >= cc::kSegRadiusMin && seg.radius_x <= cc::kSegRadiusMax);
            CC_CHECK(std::isfinite(seg.radius_y) && seg.radius_y >= cc::kSegRadiusMin && seg.radius_y <= cc::kSegRadiusMax);
        }
        if (g.blueprint.bilateral_symmetry) {
            const auto sides = cc::compute_segment_sides(g.blueprint);
            for (uint32_t k = 1; k < g.blueprint.count; ++k) {
                if (sides[k] != 0) {
                    const int8_t mk = cc::find_mirror_segment(g.blueprint, k);
                    CC_CHECK(mk >= 1 && static_cast<uint32_t>(mk) < g.blueprint.count);
                }
            }
        }
        CC_CHECK(g.brain.synapse_count <= cc::kMaxBrainSynapses);
        CC_CHECK(std::isfinite(g.traits.diet) && g.traits.diet >= 0.0f && g.traits.diet <= 1.0f);
        CC_CHECK(std::isfinite(g.traits.aquatic_terrestrial) &&
                 g.traits.aquatic_terrestrial >= 0.0f && g.traits.aquatic_terrestrial <= 1.0f);
        CC_CHECK(std::isfinite(g.traits.buoyancy_bias) &&
                 g.traits.buoyancy_bias >= -1.0f && g.traits.buoyancy_bias <= 1.0f);
        CC_CHECK(g.traits.mutation_rate >= 0.005f && g.traits.mutation_rate <= 0.45f);
        CC_CHECK(g.traits.offspring_energy_share >= 0.20f && g.traits.offspring_energy_share <= 0.65f);
        CC_CHECK(std::isfinite(g.traits.sociability) && g.traits.sociability >= 0.0f && g.traits.sociability <= 1.0f);
        CC_CHECK(std::isfinite(g.traits.dominance_drive) && g.traits.dominance_drive >= 0.0f && g.traits.dominance_drive <= 1.0f);
        CC_CHECK(std::isfinite(g.traits.parental_care) && g.traits.parental_care >= 0.0f && g.traits.parental_care <= 1.0f);
        CC_CHECK(std::isfinite(g.traits.pack_coordination) && g.traits.pack_coordination >= 0.0f && g.traits.pack_coordination <= 1.0f);
        CC_CHECK(std::isfinite(g.traits.sexual_dimorphism) && g.traits.sexual_dimorphism >= 0.0f && g.traits.sexual_dimorphism <= 1.0f);
        if (std::abs(g.traits.aquatic_terrestrial - orig_hab) > 0.02f) saw_hab_change = true;
        if (g.blueprint.count != orig_cnt) saw_size_change = true;
    }
    CC_CHECK(total_muts > 100U);
    CC_CHECK(saw_hab_change);
    CC_CHECK(saw_size_change);

    // Stress-test 150 bilateral-preserving subtree crossovers between Quadruped Grazer and Aquatic Hunter.
    const cc::Genome a = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
    const cc::Genome b = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::AquaticHunter));
    bool saw_mixed_traits = false;
    bool saw_mixed_habitat = false;
    for (int i = 0; i < 150; ++i) {
        const cc::Genome child = cc::crossover_genomes_raw(a, b, rng);
        CC_CHECK(child.blueprint.count >= 1U && child.blueprint.count <= cc::kMaxBodySegments);
        CC_CHECK(child.blueprint.segments[0].type == cc::OrganType::Core);
        CC_CHECK(child.blueprint.bilateral_symmetry);
        const auto sides = cc::compute_segment_sides(child.blueprint);
        for (uint32_t k = 1; k < child.blueprint.count; ++k) {
            CC_CHECK(child.blueprint.segments[k].parent_idx >= 0 &&
                     static_cast<uint32_t>(child.blueprint.segments[k].parent_idx) < k);
            if (sides[k] != 0) {
                CC_CHECK(cc::find_mirror_segment(child.blueprint, k) >= 1);
            }
        }
        CC_CHECK(child.brain.synapse_count >= 1U && child.brain.synapse_count <= cc::kMaxBrainSynapses);
        if (child.traits.diet > 0.08f && child.traits.diet < 0.90f) {
            saw_mixed_traits = true;
        }
        if (child.traits.aquatic_terrestrial > 0.15f && child.traits.aquatic_terrestrial < 0.85f) {
            saw_mixed_habitat = true;
        }
    }
    CC_CHECK(saw_mixed_traits);
    CC_CHECK(saw_mixed_habitat);

    // Bilaterally symmetric organisms MUST be able to lose paired distal segments via pruning mutations!
    {
        cc::BodyBlueprint sym_bp = cc::make_quadruped_grazer_blueprint();
        CC_CHECK(sym_bp.bilateral_symmetry && sym_bp.count >= 8U);

        bool shrank_while_symmetric = false;
        cc::Rng sym_rng(919191ULL);
        for (int trial = 0; trial < 80; ++trial) {
            cc::BodyBlueprint cur = sym_bp;
            (void)cc::mutate_blueprint(cur, sym_rng, 0.9f);
            if (cur.bilateral_symmetry && cur.count < sym_bp.count) {
                shrank_while_symmetric = true;
                break;
            }
        }
        CC_CHECK(shrank_while_symmetric);
    }
}

void test_phylogeny_tracker_clades_and_extinction() {
    cc::PhylogenyTracker phy;
    const cc::Genome aut = make_archetype_genome(0);
    const cc::Genome prd = make_archetype_genome(2);

    const uint32_t s1 = phy.register_founder_species(aut, 1ULL, 0ULL, 1U);
    CC_CHECK_EQ(s1, 1U);
    phy.on_entity_spawned(s1, 0U, 0ULL);
    CC_CHECK_EQ(phy.extant_species_count(), 1U);

    // Close variant remains in species 1.
    cc::Genome near = aut;
    near.traits.base_r = 0.22f;
    const uint32_t c_same = phy.classify_offspring(s1, near, 2ULL, 10ULL, 0.28f);
    CC_CHECK_EQ(c_same, s1);

    // Distant mutant branches into a new daughter clade with parent_species_id == s1!
    const uint32_t s2 = phy.classify_offspring(s1, prd, 3ULL, 20ULL, 0.28f);
    CC_CHECK(s2 != s1);
    phy.on_entity_spawned(s2, 1U, 20ULL);
    CC_CHECK_EQ(phy.extant_species_count(), 2U);
    const auto* rec2 = phy.find_species(s2);
    CC_CHECK(rec2 != nullptr);
    CC_CHECK_EQ(rec2->parent_species_id, s1);
    CC_CHECK_EQ(rec2->max_generation, 1U);

    // A second similar drifted sibling from s1 clusters into extant daughter clade s2
    // instead of fragmenting into duplicate 1-entity clades!
    cc::Genome prd_sib = prd;
    prd_sib.traits.base_g = 0.24f;
    const uint32_t s2_sib = phy.classify_offspring(s1, prd_sib, 4ULL, 22ULL, 0.28f);
    CC_CHECK_EQ(s2_sib, s2);
    CC_CHECK_EQ(phy.total_species_count(), 2U);

    // Extinction tracking.
    phy.on_entity_died(s1, 35ULL);
    CC_CHECK_EQ(phy.extant_species_count(), 1U);
    CC_CHECK_EQ(phy.extinct_species_count(), 1U);
    const auto* rec1 = phy.find_species(s1);
    CC_CHECK(rec1 != nullptr);
    CC_CHECK_EQ(rec1->alive_count, 0U);
    CC_CHECK_EQ(rec1->extinct_tick, 35ULL);

    // If s2 also goes extinct, a later mutant from s1 branches a fresh clade s3 (does not resurrect s2).
    phy.on_entity_died(s2, 40ULL);
    const uint32_t s3 = phy.classify_offspring(s1, prd, 5ULL, 45ULL, 0.28f);
    CC_CHECK(s3 != s1 && s3 != s2);
}

void test_asexual_reproduction_guards_and_matter_conservation() {
    cc::WorldConfig cfg = make_calm_world();
    cfg.repro_min_age_ticks = 5;
    cfg.repro_cooldown_ticks = 60;
    cfg.mutation_rate_scale = 2.0f;
    cc::Simulation sim(cfg);

    const cc::Genome g = make_archetype_genome(1);
    cc::EntitySpawnDesc d{};
    d.x = 256.0f;
    d.y = 256.0f;
    d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
    d.species_id = 1U;
    d.use_blueprint = true;
    d.blueprint = g.blueprint;
    d.use_brain = true;
    d.brain = g.brain;
    d.traits = g.traits;
    d.traits.repro_energy_ratio = 0.70f;
    d.traits.offspring_energy_share = 0.45f;
    d.traits.mutation_rate = 0.20f;
    d.use_traits_color = true;
    d.initial_energy_ratio = 0.90f;
    d.drag_scale = cfg.linear_drag;

    const auto hp = sim.spawn_entity(d);
    auto& pool = sim.entities_mut();
    pool.actuators[pool.resolve_dense(hp)].want_reproduce_asexual = true;

    const double matter_before = sim.compute_stats().total_matter;

    // During first 4 ticks, age < repro_min_age_ticks (5) -> must NOT reproduce yet!
    sim.step_n(4);
    CC_CHECK_EQ(pool.count(), 1U);
    CC_CHECK_EQ(sim.compute_stats().total_asexual_births, 0ULL);

    // On tick 5, age reaches 5 -> reproduces asexually!
    const float parent_e_before = pool.energy[pool.resolve_dense(hp)];
    sim.step();
    CC_CHECK_EQ(pool.count(), 2U);
    CC_CHECK_EQ(sim.compute_stats().total_asexual_births, 1ULL);
    const uint32_t pi = pool.resolve_dense(hp);
    const uint32_t ci = (pi == 0U) ? 1U : 0U;
    CC_CHECK(pool.energy[pi] < parent_e_before * 0.65f);
    CC_CHECK(pool.repro_cooldown[pi] > 0U);
    CC_CHECK_EQ(pool.generation[ci], 1U);
    CC_CHECK_EQ(pool.body[ci].grown_count, 1U); // Born as 1-cell zygote
    CC_CHECK_EQ(pool.parent_id[ci], pool.id[pi]);

    // While on cooldown, cannot reproduce again immediately.
    pool.energy[pi] = pool.max_energy[pi];
    sim.step_n(5);
    CC_CHECK_EQ(sim.compute_stats().total_asexual_births, 1ULL);

    // Closed-system matter strictly conserved!
    const double matter_after = sim.compute_stats().total_matter;
    CC_CHECK(std::abs(matter_after - matter_before) / matter_before < 1e-4);
}

void test_sexual_reproduction_and_reproductive_isolation() {
    // Part A: Genetically compatible pair mates at lower sexual energy threshold!
    {
        cc::WorldConfig cfg = make_calm_world();
        cfg.repro_min_age_ticks = 0;
        cfg.repro_cooldown_ticks = 80;
        cfg.sexual_energy_cost_scale = 0.60f;
        cfg.mating_distance_threshold = 0.35f;
        cc::Simulation sim(cfg);

        const cc::Genome ga = make_archetype_genome(1);
        cc::Genome gb = ga;
        gb.traits.base_r = 0.50f; // slight variation, well within mating threshold
        CC_CHECK(cc::compute_genome_distance(ga, gb) < cfg.mating_distance_threshold);

        auto make_mate = [&](const cc::Genome& g, float x) {
            cc::EntitySpawnDesc d{};
            d.x = x;
            d.y = 256.0f;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            d.species_id = 1U;
            d.use_blueprint = true;
            d.blueprint = g.blueprint;
            d.use_brain = true;
            d.brain = g.brain;
            d.traits = g.traits;
            d.traits.repro_energy_ratio = 0.80f; // asexual threshold = 0.80, sexual = 0.80 * 0.60 = 0.48
            d.use_traits_color = true;
            d.initial_energy_ratio = 0.58f;      // ABOVE sexual threshold, BELOW asexual threshold!
            d.drag_scale = cfg.linear_drag;
            return d;
        };

        const auto h1 = sim.spawn_entity(make_mate(ga, 250.0f));
        const auto h2 = sim.spawn_entity(make_mate(gb, 255.0f)); // touching!
        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h1)].want_reproduce_sexual = true;
        pool.actuators[pool.resolve_dense(h2)].want_reproduce_sexual = true;
        pool.actuators[pool.resolve_dense(h1)].want_reproduce_asexual = true; // should NOT trigger!
        pool.actuators[pool.resolve_dense(h2)].want_reproduce_asexual = true;

        const double matter_before = sim.compute_stats().total_matter;
        sim.step();

        const auto st = sim.compute_stats();
        CC_CHECK_EQ(st.total_sexual_births, 1ULL);
        CC_CHECK_EQ(st.total_asexual_births, 0ULL);
        CC_CHECK_EQ(pool.count(), 3U);
        CC_CHECK(pool.repro_cooldown[pool.resolve_dense(h1)] > 0U);
        CC_CHECK(pool.repro_cooldown[pool.resolve_dense(h2)] > 0U);
        CC_CHECK(std::abs(st.total_matter - matter_before) / matter_before < 1e-4);
    }

    // Part B: Genetically distant species (Autotroph + Predator) are reproductively isolated!
    {
        cc::WorldConfig cfg = make_calm_world();
        cfg.repro_min_age_ticks = 0;
        cfg.mating_distance_threshold = 0.35f;
        cc::Simulation sim(cfg);

        const cc::Genome aut = make_archetype_genome(0);
        const cc::Genome prd = make_archetype_genome(2);
        CC_CHECK(cc::compute_genome_distance(aut, prd) > cfg.mating_distance_threshold);

        auto make_ent = [&](const cc::Genome& g, float x, uint32_t sid) {
            cc::EntitySpawnDesc d{};
            d.x = x;
            d.y = 256.0f;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            d.species_id = sid;
            d.use_blueprint = true;
            d.blueprint = g.blueprint;
            d.use_brain = true;
            d.brain = g.brain;
            d.traits = g.traits;
            d.use_traits_color = true;
            d.initial_energy_ratio = 0.90f;
            d.drag_scale = cfg.linear_drag;
            return d;
        };

        const auto h1 = sim.spawn_entity(make_ent(aut, 250.0f, 1U));
        const auto h2 = sim.spawn_entity(make_ent(prd, 255.0f, 2U));
        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h1)].want_reproduce_sexual = true;
        pool.actuators[pool.resolve_dense(h2)].want_reproduce_sexual = true;

        sim.step();
        CC_CHECK_EQ(sim.compute_stats().total_sexual_births, 0ULL);
        CC_CHECK_EQ(pool.count(), 2U);
    }

    // Part C: mating_preference trait modulates asexual vs sexual energy thresholds!
    {
        auto run_asex_trial = [](float mating_pref) -> uint64_t {
            cc::WorldConfig cfg = make_calm_world();
            cfg.repro_min_age_ticks = 0;
            cfg.repro_cooldown_ticks = 20;
            cc::Simulation sim(cfg);

            const cc::Genome g = make_archetype_genome(1);
            cc::EntitySpawnDesc d{};
            d.x = 256.0f; d.y = 256.0f;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            d.species_id = 1U;
            d.use_blueprint = true; d.blueprint = g.blueprint;
            d.use_brain = true; d.brain = g.brain;
            d.traits = g.traits;
            d.traits.repro_energy_ratio = 0.80f;
            d.traits.mating_preference = mating_pref;
            d.initial_energy_ratio = 0.76f; // Between 0.80*0.875 (0.70) and 0.80*1.125 (0.90)
            d.drag_scale = cfg.linear_drag;

            const auto h = sim.spawn_entity(d);
            sim.entities_mut().actuators[sim.entities().resolve_dense(h)].want_reproduce_asexual = true;
            sim.step();
            return sim.compute_stats().total_asexual_births;
        };
        CC_CHECK_EQ(run_asex_trial(0.0f), 1ULL); // Asexual-biased reproduces at 0.76 energy
        CC_CHECK_EQ(run_asex_trial(1.0f), 0ULL); // Sexual-biased holds off asexual budding at 0.76
    }

    // Part D: Simultaneous lethal combat in Step 2A blocks dead organism from mating + exact 1-tick cooldown!
    {
        cc::WorldConfig cfg = make_calm_world();
        cfg.repro_min_age_ticks = 0;
        cfg.repro_cooldown_ticks = 1;
        cfg.spike_base_damage = 500.0f; // Instant lethal Core hit
        cc::Simulation sim(cfg);

        // Entity 0 (predator with Spike, m=0) kills Entity 2 (Core, j=2) before pair (1, 2) mates!
        cc::BodyBlueprint spike_bp{};
        spike_bp.count = 2;
        spike_bp.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
        cc::SegmentGene spk{};
        spk.parent_idx = 0; spk.type = cc::OrganType::Spike; spk.attach_u = 1.0f;
        spk.length = 4.5f; spk.radius_x = 2.5f; spk.radius_y = 2.5f;
        spike_bp.segments[1] = spk;
        spike_bp = cc::sanitize_blueprint(spike_bp);

        cc::BodyBlueprint core_bp{};
        core_bp.count = 1;
        core_bp.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
        core_bp.segments[0].radius_x = 3.0f;
        core_bp.segments[0].radius_y = 3.0f;
        core_bp = cc::sanitize_blueprint(core_bp);

        cc::EntitySpawnDesc pred{};
        pred.x = 247.0f; pred.y = 256.0f; pred.yaw = 0.0f; pred.vx = 25.0f;
        pred.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        pred.species_id = 1U;
        pred.use_blueprint = true; pred.blueprint = spike_bp;
        pred.initial_energy_ratio = 0.8f;

        cc::EntitySpawnDesc mate1{};
        mate1.x = 256.0f; mate1.y = 256.0f;
        mate1.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        mate1.species_id = 2U;
        mate1.use_blueprint = true; mate1.blueprint = core_bp;
        mate1.initial_energy_ratio = 0.9f;

        cc::EntitySpawnDesc mate2 = mate1;
        mate2.x = 252.0f; // Touches BOTH predator's spike AND mate1!

        (void)sim.spawn_entity(pred);
        const auto hm1 = sim.spawn_entity(mate1);
        const auto hm2 = sim.spawn_entity(mate2);
        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(hm1)].want_reproduce_sexual = true;
        pool.actuators[pool.resolve_dense(hm2)].want_reproduce_sexual = true;

        sim.step();
        // mate2 was killed by pred (index 0) before pair (1, 2) ran -> MUST NOT mate while dead!
        CC_CHECK(!pool.is_alive(hm2));
        CC_CHECK_EQ(sim.compute_stats().total_sexual_births, 0ULL);
    }

    // Part E: Sexual mating with repro_cooldown_ticks == 1 enforces full 1-tick cooldown.
    {
        cc::WorldConfig cfg = make_calm_world();
        cfg.repro_min_age_ticks = 0;
        cfg.repro_cooldown_ticks = 1;
        cfg.sexual_energy_cost_scale = 0.50f;
        cc::Simulation sim(cfg);

        const cc::Genome g = make_archetype_genome(1);
        auto make_m = [&](float x) {
            cc::EntitySpawnDesc d{};
            d.x = x; d.y = 256.0f;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            d.species_id = 1U;
            d.use_blueprint = true; d.blueprint = g.blueprint;
            d.use_brain = true; d.brain = g.brain;
            d.traits = g.traits;
            d.traits.repro_energy_ratio = 0.50f;
            d.initial_energy_ratio = 0.95f;
            d.drag_scale = cfg.linear_drag;
            return d;
        };
        const auto h1 = sim.spawn_entity(make_m(250.0f));
        const auto h2 = sim.spawn_entity(make_m(255.0f));
        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h1)].want_reproduce_sexual = true;
        pool.actuators[pool.resolve_dense(h2)].want_reproduce_sexual = true;

        sim.step();
        CC_CHECK_EQ(sim.compute_stats().total_sexual_births, 1ULL);
        CC_CHECK_EQ(pool.repro_cooldown[pool.resolve_dense(h1)], 1U);
        CC_CHECK_EQ(pool.repro_cooldown[pool.resolve_dense(h2)], 1U);
    }
}

void test_speciation_branching_and_abiogenesis_floor() {
    // Part A: Speciation clade branching under high mutation rate + low speciation threshold.
    {
        cc::WorldConfig cfg = make_calm_world();
        cfg.day_length_ticks = 40; // Fast day cycle so autotrophs get full sunlight promptly
        cfg.repro_min_age_ticks = 1;
        cfg.repro_cooldown_ticks = 4;
        cfg.spore_cooldown_ticks = 4;
        cfg.mutation_rate_scale = 3.5f;
        cfg.speciation_threshold = 0.08f;
        cfg.photosynthesis_rate = 80.0f;
        cfg.initial_dissolved_nutrient = 4.0f;
        cc::Simulation sim(cfg);

        const cc::Genome aut = make_archetype_genome(0);
        for (int k = 0; k < 4; ++k) {
            cc::EntitySpawnDesc d{};
            d.x = 180.0f + static_cast<float>(k) * 45.0f;
            d.y = 256.0f;
            d.species_id = 1U;
            d.use_blueprint = true;
            d.blueprint = aut.blueprint;
            d.use_brain = true;
            d.brain = aut.brain;
            d.traits = aut.traits;
            d.traits.repro_energy_ratio = 0.50f;
            d.traits.mutation_rate = 0.30f;
            d.use_traits_color = true;
            d.initial_energy_ratio = 0.95f;
            d.drag_scale = cfg.linear_drag;
            (void)sim.spawn_entity(d);
        }

        sim.step_n(120);
        const auto st = sim.compute_stats();
        CC_CHECK((st.total_asexual_births + st.total_sexual_births + st.total_spores_launched) > 0ULL);
        CC_CHECK(st.total_species > 1U);
        bool found_daughter_clade = false;
        for (const auto& rec : sim.phylogeny().all_species()) {
            if (rec.parent_species_id != 0U) {
                found_daughter_clade = true;
                break;
            }
        }
        CC_CHECK(found_daughter_clade);
    }

    // Part B: Soft abiogenesis floor revives an empty world while conserving 100% of closed-system matter!
    {
        cc::WorldConfig cfg = make_calm_world();
        cfg.initial_entities = 0;
        cfg.abiogenesis_floor = 6;
        cfg.abiogenesis_interval_ticks = 10;
        cfg.abiogenesis_batch = 2;
        cfg.basal_energy_burn = 0.02f;
        cc::Simulation sim(cfg);

        CC_CHECK_EQ(sim.entities().count(), 0U);
        const double matter0 = sim.compute_stats().total_matter;
        CC_CHECK(matter0 > 0.0);

        sim.step_n(35);
        const auto st = sim.compute_stats();
        CC_CHECK_EQ(st.alive_entities, 6U);
        CC_CHECK_EQ(st.total_abiogenesis_spawns, 6ULL);
        CC_CHECK(st.extant_species >= 1U);
        CC_CHECK(std::abs(st.total_matter - matter0) / matter0 < 1e-4);
    }
}

void test_evolutionary_multithread_determinism() {
    for (cc::Topology topo : {cc::Topology::Toroidal, cc::Topology::Bounded}) {
        cc::WorldConfig base{};
        base.world_width = 512.0f;
        base.world_height = 512.0f;
        base.grid_width = 32;
        base.grid_height = 32;
        base.spatial_cell_size = 32.0f;
        base.topology = topo;
        base.seed = topo == cc::Topology::Toroidal ? 5555ULL : 7777ULL;
        base.max_entities = 2048;
        base.initial_entities = 220;
        base.day_length_ticks = 120;
        base.rock_threshold = 0.70f;
        base.repro_min_age_ticks = 10;
        base.repro_cooldown_ticks = 20;
        base.spore_cooldown_ticks = 25;
        base.photosynthesis_rate = 24.0f;
        base.graze_rate = 2.5f;
        base.initial_plant_biomass = 1.2f;
        base.initial_dissolved_nutrient = 2.5f;
        base.speciation_threshold = 0.12f;
        base.mutation_rate_scale = 2.5f;
        base.abiogenesis_floor = 20;
        base.abiogenesis_interval_ticks = 20;
        base.determinism_mode = cc::DeterminismMode::StrictBitwise;
        base.dt = 1.0f / 30.0f;

        base.num_threads = 1;
        cc::Simulation ref(base);
        const double m0 = ref.compute_stats().total_matter;
        ref.step_n(160);
        const uint64_t ref_hash = ref.compute_state_hash();
        const auto st = ref.compute_stats();

        // Confirm real reproduction & speciation actually occurred during the determinism test!
        CC_CHECK((st.total_asexual_births + st.total_sexual_births + st.total_spores_launched) > 0ULL);
        CC_CHECK(st.total_species > 6U);
        CC_CHECK(std::abs(st.total_matter - m0) / m0 < 1e-4);

        for (uint32_t tc : {2U, 4U, 8U}) {
            cc::WorldConfig cfg = base;
            cfg.num_threads = tc;
            cc::Simulation sim(cfg);
            sim.step_n(160);
            CC_CHECK_EQ(sim.compute_state_hash(), ref_hash);
        }
    }
}

void test_blueprint_mutation_and_crossover_edge_cases() {
    cc::Rng rng(0xED6ECA5EULL);

    // 1. 1-segment Core-only blueprint (both symmetric and asymmetric) must bud cleanly.
    for (bool sym : {true, false}) {
        cc::BodyBlueprint single{};
        single.bilateral_symmetry = sym;
        single.count = 1;
        single.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);

        bool ever_grew = false;
        cc::BodyBlueprint cur = single;
        for (int i = 0; i < 40; ++i) {
            (void)cc::mutate_blueprint(cur, rng, 0.9f);
            CC_CHECK(cur.count >= 1U && cur.count <= cc::kMaxBodySegments);
            CC_CHECK(cur.segments[0].type == cc::OrganType::Core);
            CC_CHECK_EQ(cur.segments[0].parent_idx, -1);
            if (cur.count > 1U) {
                ever_grew = true;
            }
            if (cur.bilateral_symmetry) {
                const auto sides = cc::compute_segment_sides(cur);
                for (uint32_t k = 1; k < cur.count; ++k) {
                    if (sides[k] != 0) {
                        const int8_t mk = cc::find_mirror_segment(cur, k);
                        CC_CHECK(mk >= 1 && static_cast<uint32_t>(mk) < cur.count);
                    }
                }
            }
        }
        CC_CHECK(ever_grew);
    }

    // 2. Maxed-out 24-segment blueprint must never overflow and must prune/mutate safely.
    cc::BodyBlueprint maxed{};
    maxed.bilateral_symmetry = false;
    maxed.count = cc::kMaxBodySegments;
    maxed.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    for (uint32_t k = 1; k < cc::kMaxBodySegments; ++k) {
        maxed.segments[k].parent_idx = static_cast<int8_t>(k % 3U == 0U ? 0U : (k - 1U));
        maxed.segments[k].type = cc::OrganType::Muscle;
        maxed.segments[k].attach_u = 0.8f;
        maxed.segments[k].attach_yaw = 0.2f * static_cast<float>(k);
    }
    maxed = cc::sanitize_blueprint(maxed);
    CC_CHECK_EQ(maxed.count, cc::kMaxBodySegments);

    bool ever_pruned = false;
    for (int i = 0; i < 40; ++i) {
        cc::BodyBlueprint copy = maxed;
        (void)cc::mutate_blueprint(copy, rng, 0.95f);
        CC_CHECK(copy.count >= 1U && copy.count <= cc::kMaxBodySegments);
        if (copy.count < cc::kMaxBodySegments) {
            ever_pruned = true;
        }
    }
    CC_CHECK(ever_pruned);

    // 3. Crossover between 1-segment parents & between symmetric/asymmetric parents stays valid.
    cc::BodyBlueprint core_only{};
    core_only.count = 1;
    core_only.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    const cc::BodyBlueprint child_single = cc::crossover_blueprints(core_only, core_only, rng);
    CC_CHECK_EQ(child_single.count, 1U);
    CC_CHECK(child_single.segments[0].type == cc::OrganType::Core);

    cc::BodyBlueprint sym_parent = cc::make_quadruped_grazer_blueprint();
    cc::BodyBlueprint asym_parent = cc::make_raptorial_predator_blueprint();
    asym_parent.bilateral_symmetry = false;
    asym_parent = cc::sanitize_blueprint(asym_parent);

    for (int i = 0; i < 30; ++i) {
        const cc::BodyBlueprint ch = cc::crossover_blueprints(sym_parent, asym_parent, rng);
        CC_CHECK(ch.count >= 1U && ch.count <= cc::kMaxBodySegments);
        const cc::BodyBlueprint ch_re = cc::sanitize_blueprint(ch);
        CC_CHECK_EQ(ch.count, ch_re.count);
        if (ch.bilateral_symmetry) {
            const auto sides = cc::compute_segment_sides(ch);
            for (uint32_t k = 1; k < ch.count; ++k) {
                if (sides[k] != 0) {
                    const int8_t mk = cc::find_mirror_segment(ch, k);
                    CC_CHECK(mk >= 1 && static_cast<uint32_t>(mk) < ch.count);
                }
            }
        }
    }

    // 4. Distance sensitivity to cpg_mirror_phase (0 vs pi), rest posture, and parent-child topology swap.
    {
        cc::BodyBlueprint gait_a = cc::make_quadruped_grazer_blueprint();
        cc::BodyBlueprint gait_b = gait_a;
        for (uint32_t k = 1; k < gait_b.count; ++k) {
            gait_b.segments[k].cpg_mirror_phase = 0.0f;
        }
        gait_b = cc::sanitize_blueprint(gait_b);
        const float d_gait_ab = cc::compute_blueprint_distance(gait_a, gait_b);
        const float d_gait_ba = cc::compute_blueprint_distance(gait_b, gait_a);
        CC_CHECK(d_gait_ab > 0.005f);
        CC_CHECK_NEAR(d_gait_ab, d_gait_ba, 1e-6f);

        cc::BodyBlueprint posture_b = gait_a;
        for (uint32_t k = 1; k < posture_b.count; ++k) {
            posture_b.segments[k].rest_pitch = 0.8f;
        }
        posture_b = cc::sanitize_blueprint(posture_b);
        CC_CHECK(cc::compute_blueprint_distance(gait_a, posture_b) > 0.005f);

        // Same organ counts/depths/shapes, different parent organ type (Spike on Mouth vs Spike on Muscle).
        cc::BodyBlueprint topo_a{};
        topo_a.count = 4;
        topo_a.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
        topo_a.segments[1].parent_idx = 0; topo_a.segments[1].type = cc::OrganType::Mouth;  topo_a.segments[1].attach_u = 1.0f;
        topo_a.segments[2].parent_idx = 0; topo_a.segments[2].type = cc::OrganType::Muscle; topo_a.segments[2].attach_u = 0.0f; topo_a.segments[2].attach_yaw = cc::kPi;
        topo_a.segments[3].parent_idx = 1; topo_a.segments[3].type = cc::OrganType::Spike;  topo_a.segments[3].attach_u = 1.0f;
        topo_a = cc::sanitize_blueprint(topo_a);

        cc::BodyBlueprint topo_b = topo_a;
        topo_b.segments[3].parent_idx = 2; // Re-parent Spike onto Muscle instead of Mouth!
        topo_b = cc::sanitize_blueprint(topo_b);
        const float d_topo = cc::compute_blueprint_distance(topo_a, topo_b);
        CC_CHECK(d_topo > 0.005f);
        CC_CHECK_NEAR(d_topo, cc::compute_blueprint_distance(topo_b, topo_a), 1e-6f);
    }

    // 5. Lateral root near sagittal plane with child + non-pi mirror phase must never flip hemispheres during mutation.
    {
        cc::BodyBlueprint near_axis{};
        near_axis.bilateral_symmetry = true;
        near_axis.count = 3;
        near_axis.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
        near_axis.segments[1].parent_idx = 0;
        near_axis.segments[1].type = cc::OrganType::Muscle;
        near_axis.segments[1].attach_u = 0.8f;
        near_axis.segments[1].attach_yaw = 0.20f;
        near_axis.segments[1].cpg_phase = 0.3f;
        near_axis.segments[1].cpg_mirror_phase = cc::kPi * 0.5f;
        near_axis.segments[2].parent_idx = 1;
        near_axis.segments[2].type = cc::OrganType::Spike;
        near_axis.segments[2].attach_u = 1.0f;
        near_axis.segments[2].attach_yaw = 0.0f; // Straight distal child
        near_axis = cc::sanitize_blueprint(near_axis);

        cc::Rng mrng(0x7A7E4A1ULL);
        for (int trial = 0; trial < 120; ++trial) {
            cc::BodyBlueprint cur = near_axis;
            (void)cc::mutate_blueprint(cur, mrng, 1.0f);
            if (cur.bilateral_symmetry) {
                const auto sides = cc::compute_segment_sides(cur);
                for (uint32_t k = 1; k < cur.count; ++k) {
                    if (sides[k] != 0) {
                        const int8_t mk = cc::find_mirror_segment(cur, k);
                        CC_CHECK(mk >= 1 && static_cast<uint32_t>(mk) < cur.count);
                        CC_CHECK_EQ(cc::find_mirror_segment(cur, static_cast<uint32_t>(mk)), static_cast<int8_t>(k));
                    }
                }
            }
        }
    }

    // 6. Asymmetric parent with centerline-attached unpaired lateral children crossed into symmetric child.
    {
        cc::BodyBlueprint asym_center{};
        asym_center.bilateral_symmetry = false;
        asym_center.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
        asym_center.segments[1].parent_idx = 0;
        asym_center.segments[1].type = cc::OrganType::Mouth;
        asym_center.segments[1].attach_u = 0.9f;
        asym_center.segments[1].attach_yaw = 0.0f; // Centerline head
        uint8_t n = 2;
        for (int i = 0; i < 8; ++i) {
            cc::SegmentGene s{};
            s.parent_idx = 1; // Lateral child attached to centerline head!
            s.type = cc::OrganType::Eye;
            s.attach_u = 0.1f * static_cast<float>(i + 1);
            s.attach_yaw = 0.8f + 0.1f * static_cast<float>(i);
            asym_center.segments[n++] = s;
        }
        asym_center.count = n;
        asym_center = cc::sanitize_blueprint(asym_center);

        const cc::BodyBlueprint sym_other = cc::make_quadruped_grazer_blueprint();
        cc::Rng crng(0xC4055001ULL);
        for (int trial = 0; trial < 40; ++trial) {
            const cc::BodyBlueprint ch = cc::crossover_blueprints(sym_other, asym_center, crng);
            CC_CHECK(ch.count >= 1U && ch.count <= cc::kMaxBodySegments);
            if (ch.bilateral_symmetry) {
                const auto sides = cc::compute_segment_sides(ch);
                for (uint32_t k = 1; k < ch.count; ++k) {
                    if (sides[k] != 0) {
                        CC_CHECK(cc::find_mirror_segment(ch, k) >= 1);
                    }
                }
            }
        }
    }
}

void test_milestone_d_mate_selection_traits_and_evolution() {
    // 1. Sanitization of NaN/Inf/out-of-bounds mate-choice traits.
    {
        cc::PhysiologyTraits bad{};
        bad.mate_pref_ornament = std::numeric_limits<float>::quiet_NaN();
        bad.mate_pref_song = 4.5f;
        bad.mate_pref_dominance = -2.0f;
        bad.mate_selectivity = std::numeric_limits<float>::infinity();
        const cc::PhysiologyTraits clean = cc::sanitize_traits(bad);
        CC_CHECK(std::isfinite(clean.mate_pref_ornament) && clean.mate_pref_ornament >= 0.0f && clean.mate_pref_ornament <= 1.0f);
        CC_CHECK_NEAR(clean.mate_pref_song, 1.0f, 1e-6f);
        CC_CHECK_NEAR(clean.mate_pref_dominance, 0.0f, 1e-6f);
        CC_CHECK(std::isfinite(clean.mate_selectivity) && clean.mate_selectivity >= 0.0f && clean.mate_selectivity <= 1.0f);
    }

    // 2. Mutation, crossover, symmetric distance & hash sensitivity for mate-selection traits.
    {
        cc::Genome ga = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::SkyGlider));
        cc::Genome gb = ga;
        gb.traits.mate_pref_ornament = 0.95f;
        gb.traits.mate_pref_song = 0.05f;
        gb.traits.mate_pref_dominance = 0.05f;
        gb.traits.mate_selectivity = 0.90f;

        const float d_ab = cc::compute_traits_distance(ga.traits, gb.traits);
        const float d_ba = cc::compute_traits_distance(gb.traits, ga.traits);
        CC_CHECK(d_ab > 0.005f);
        CC_CHECK_NEAR(d_ab, d_ba, 1e-6f);

        cc::StateHasher ha, hb;
        cc::hash_genome(ga, ha);
        cc::hash_genome(gb, hb);
        CC_CHECK(ha.finish() != hb.finish());

        cc::Rng rng(0xD00D1234ULL);
        bool orn_changed = false;
        bool song_changed = false;
        bool dom_changed = false;
        bool sel_changed = false;
        cc::PhysiologyTraits cur = ga.traits;
        for (int s = 0; s < 60; ++s) {
            (void)cc::mutate_traits(cur, rng, 0.35f);
            CC_CHECK(cur.mate_pref_ornament >= 0.0f && cur.mate_pref_ornament <= 1.0f);
            CC_CHECK(cur.mate_pref_song >= 0.0f && cur.mate_pref_song <= 1.0f);
            CC_CHECK(cur.mate_pref_dominance >= 0.0f && cur.mate_pref_dominance <= 1.0f);
            CC_CHECK(cur.mate_selectivity >= 0.0f && cur.mate_selectivity <= 1.0f);
            if (std::abs(cur.mate_pref_ornament - ga.traits.mate_pref_ornament) > 1e-4f) orn_changed = true;
            if (std::abs(cur.mate_pref_song - ga.traits.mate_pref_song) > 1e-4f) song_changed = true;
            if (std::abs(cur.mate_pref_dominance - ga.traits.mate_pref_dominance) > 1e-4f) dom_changed = true;
            if (std::abs(cur.mate_selectivity - ga.traits.mate_selectivity) > 1e-4f) sel_changed = true;
        }
        CC_CHECK(orn_changed && song_changed && dom_changed && sel_changed);

        const cc::PhysiologyTraits crossed = cc::crossover_traits(ga.traits, gb.traits, rng);
        CC_CHECK(crossed.mate_pref_ornament >= std::min(ga.traits.mate_pref_ornament, gb.traits.mate_pref_ornament) - 1e-6f);
        CC_CHECK(crossed.mate_pref_ornament <= std::max(ga.traits.mate_pref_ornament, gb.traits.mate_pref_ornament) + 1e-6f);
        CC_CHECK(crossed.mate_selectivity >= std::min(ga.traits.mate_selectivity, gb.traits.mate_selectivity) - 1e-6f);
        CC_CHECK(crossed.mate_selectivity <= std::max(ga.traits.mate_selectivity, gb.traits.mate_selectivity) + 1e-6f);
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_genetic_distance_properties);
    CC_RUN_TEST(test_mutation_and_crossover_invariants);
    CC_RUN_TEST(test_blueprint_mutation_and_crossover_edge_cases);
    CC_RUN_TEST(test_phylogeny_tracker_clades_and_extinction);
    CC_RUN_TEST(test_asexual_reproduction_guards_and_matter_conservation);
    CC_RUN_TEST(test_sexual_reproduction_and_reproductive_isolation);
    CC_RUN_TEST(test_speciation_branching_and_abiogenesis_floor);
    CC_RUN_TEST(test_evolutionary_multithread_determinism);
    CC_RUN_TEST(test_milestone_d_mate_selection_traits_and_evolution);
    return cc_test::summary("test_genetics_and_speciation");
}
