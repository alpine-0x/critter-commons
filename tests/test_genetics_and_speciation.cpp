#include "test_framework.hpp"

#include "cc/genetics.hpp"
#include "cc/simulation.hpp"

#include <cmath>
#include <vector>

namespace {

cc::Genome make_archetype_genome(int idx) {
    cc::Genome g{};
    switch (idx) {
        case 0:
            g.blueprint = cc::make_autotroph_blueprint();
            g.program = cc::make_autotroph_program();
            g.traits.diet = 0.0f;
            g.traits.base_r = 0.2f; g.traits.base_g = 0.85f; g.traits.base_b = 0.3f;
            break;
        case 1:
            g.blueprint = cc::make_grazer_blueprint();
            g.program = cc::make_grazer_program();
            g.traits.diet = 0.1f;
            g.traits.base_r = 0.35f; g.traits.base_g = 0.8f; g.traits.base_b = 0.65f;
            break;
        default:
            g.blueprint = cc::make_predator_blueprint();
            g.program = cc::make_predator_program();
            g.traits.diet = 0.95f;
            g.traits.toxin_resistance = 0.45f;
            g.traits.base_r = 0.9f; g.traits.base_g = 0.2f; g.traits.base_b = 0.2f;
            break;
    }
    cc::sanitize_genome(g);
    return g;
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
    const cc::Genome grz = make_archetype_genome(1);
    const cc::Genome prd = make_archetype_genome(2);

    // Exact identity = 0
    CC_CHECK_NEAR(cc::compute_genome_distance(aut, aut), 0.0f, 1e-6f);
    CC_CHECK_NEAR(cc::compute_genome_distance(prd, prd), 0.0f, 1e-6f);

    // Exact symmetry
    CC_CHECK_NEAR(cc::compute_genome_distance(aut, prd), cc::compute_genome_distance(prd, aut), 1e-6f);
    CC_CHECK_NEAR(cc::compute_genome_distance(grz, prd), cc::compute_genome_distance(prd, grz), 1e-6f);

    // Distinct archetypes have substantial genetic distance (> default speciation threshold 0.28)
    const float d_aut_prd = cc::compute_genome_distance(aut, prd);
    CC_CHECK(d_aut_prd > 0.45f);

    // Small single-trait tweak produces tiny distance
    cc::Genome aut_near = aut;
    aut_near.traits.diet = 0.05f;
    const float d_near = cc::compute_genome_distance(aut, aut_near);
    CC_CHECK(d_near > 0.0f && d_near < 0.05f);

    // Programs differing ONLY in src2 (Select / Clamp) must have strictly positive distance!
    cc::GpProgram pa{}, pb{};
    pa.length = 1;
    pb.length = 1;
    pa.code[0] = cc::gp_inst_ternary(cc::GpOpcode::Select, cc::O_THRUST, cc::M0, cc::M1, cc::M2);
    pb.code[0] = cc::gp_inst_ternary(cc::GpOpcode::Select, cc::O_THRUST, cc::M0, cc::M1, cc::M3);
    CC_CHECK(cc::compute_program_distance(pa, pb) > 0.01f);
    CC_CHECK_NEAR(cc::compute_program_distance(pa, pb), cc::compute_program_distance(pb, pa), 1e-6f);
}

void test_mutation_and_crossover_invariants() {
    cc::Rng rng(424242ULL);
    cc::Genome g = make_archetype_genome(1);

    // Zero mutation rate makes zero changes.
    cc::Genome copy = g;
    const uint32_t m0 = cc::mutate_genome(copy, rng, 0.0f);
    CC_CHECK_EQ(m0, 0U);
    CC_CHECK_NEAR(cc::compute_genome_distance(g, copy), 0.0f, 1e-6f);

    // Stress-test 300 sequential mutations with high rate: invariants ALWAYS hold!
    uint32_t total_muts = 0;
    for (int step = 0; step < 300; ++step) {
        total_muts += cc::mutate_genome(g, rng, 2.5f);
        CC_CHECK(g.blueprint.count >= 1U && g.blueprint.count <= cc::kMaxBodyCells);
        CC_CHECK_EQ(g.blueprint.cells[0].q, 0);
        CC_CHECK_EQ(g.blueprint.cells[0].r, 0);
        CC_CHECK(g.blueprint.cells[0].type == cc::CellType::Core);
        CC_CHECK(g.program.length <= cc::kMaxGpInstructions);
        CC_CHECK(std::isfinite(g.traits.diet) && g.traits.diet >= 0.0f && g.traits.diet <= 1.0f);
        CC_CHECK(g.traits.mutation_rate >= 0.005f && g.traits.mutation_rate <= 0.45f);
        CC_CHECK(g.traits.offspring_energy_share >= 0.20f && g.traits.offspring_energy_share <= 0.65f);
    }
    CC_CHECK(total_muts > 100U);

    // Stress-test 150 crossovers between distinct archetypes.
    const cc::Genome a = make_archetype_genome(0);
    const cc::Genome b = make_archetype_genome(2);
    bool saw_mixed_traits = false;
    for (int i = 0; i < 150; ++i) {
        const cc::Genome child = cc::crossover_genomes_raw(a, b, rng);
        CC_CHECK(child.blueprint.count >= 1U && child.blueprint.count <= cc::kMaxBodyCells);
        CC_CHECK(child.blueprint.cells[0].type == cc::CellType::Core);
        CC_CHECK(child.program.length >= 1U && child.program.length <= cc::kMaxGpInstructions);
        if (child.traits.diet > 0.05f && child.traits.diet < 0.90f) {
            saw_mixed_traits = true;
        }
    }
    CC_CHECK(saw_mixed_traits);

    // Bilaterally symmetric organisms MUST be able to lose paired lateral organs via removal mutations!
    {
        cc::BodyBlueprint sym_bp{};
        sym_bp.bilateral_symmetry = true;
        sym_bp.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        sym_bp.cells[1] = {0, 1, cc::CellType::Photosynthesizer, 1, 0}; // mirrors to (1, -1)
        sym_bp.cells[2] = {-1, 1, cc::CellType::Fat, 2, 0};             // mirrors to (0, -1)
        sym_bp.count = 3;
        sym_bp = cc::sanitize_blueprint(sym_bp);
        CC_CHECK_EQ(sym_bp.count, 5U);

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
    d.use_program = true;
    d.program = g.program;
    d.traits = g.traits;
    d.traits.repro_energy_ratio = 0.70f;
    d.traits.offspring_energy_share = 0.45f;
    d.traits.mutation_rate = 0.20f;
    d.use_traits_color = true;
    d.initial_energy_ratio = 0.90f;
    d.cell_radius = cfg.hex_cell_radius;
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
            d.use_program = true;
            d.program = g.program;
            d.traits = g.traits;
            d.traits.repro_energy_ratio = 0.80f; // asexual threshold = 0.80, sexual = 0.80 * 0.60 = 0.48
            d.use_traits_color = true;
            d.initial_energy_ratio = 0.58f;      // ABOVE sexual threshold, BELOW asexual threshold!
            d.cell_radius = cfg.hex_cell_radius;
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
            d.use_program = true;
            d.program = g.program;
            d.traits = g.traits;
            d.use_traits_color = true;
            d.initial_energy_ratio = 0.90f;
            d.cell_radius = cfg.hex_cell_radius;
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
            d.use_program = true; d.program = g.program;
            d.traits = g.traits;
            d.traits.repro_energy_ratio = 0.80f;
            d.traits.mating_preference = mating_pref;
            d.initial_energy_ratio = 0.76f; // Between 0.80*0.875 (0.70) and 0.80*1.125 (0.90)
            d.cell_radius = cfg.hex_cell_radius;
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
        spike_bp.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        spike_bp.cells[1] = {1, 0, cc::CellType::Spike, 0, 0};
        spike_bp = cc::sanitize_blueprint(spike_bp);

        cc::BodyBlueprint core_bp{};
        core_bp.count = 1;
        core_bp.cells[0] = {0, 0, cc::CellType::Core, 0, 0};
        core_bp = cc::sanitize_blueprint(core_bp);

        cc::EntitySpawnDesc pred{};
        pred.x = 243.0f; pred.y = 256.0f; pred.angle = 0.0f; pred.vx = 25.0f;
        pred.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        pred.species_id = 1U;
        pred.use_blueprint = true; pred.blueprint = spike_bp;
        pred.cell_radius = 4.0f; pred.initial_energy_ratio = 0.8f;

        cc::EntitySpawnDesc mate1{};
        mate1.x = 256.0f; mate1.y = 256.0f;
        mate1.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        mate1.species_id = 2U;
        mate1.use_blueprint = true; mate1.blueprint = core_bp;
        mate1.cell_radius = 4.0f; mate1.initial_energy_ratio = 0.9f;

        cc::EntitySpawnDesc mate2 = mate1;
        mate2.x = 251.0f; // Touches BOTH predator's spike (at ~251) AND mate1 (at 256)!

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
            d.use_program = true; d.program = g.program;
            d.traits = g.traits;
            d.traits.repro_energy_ratio = 0.50f;
            d.initial_energy_ratio = 0.95f;
            d.cell_radius = cfg.hex_cell_radius;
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
            d.use_program = true;
            d.program = aut.program;
            d.traits = aut.traits;
            d.traits.repro_energy_ratio = 0.50f;
            d.traits.mutation_rate = 0.30f;
            d.use_traits_color = true;
            d.initial_energy_ratio = 0.95f;
            d.cell_radius = cfg.hex_cell_radius;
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

} // namespace

int main() {
    CC_RUN_TEST(test_genetic_distance_properties);
    CC_RUN_TEST(test_mutation_and_crossover_invariants);
    CC_RUN_TEST(test_phylogeny_tracker_clades_and_extinction);
    CC_RUN_TEST(test_asexual_reproduction_guards_and_matter_conservation);
    CC_RUN_TEST(test_sexual_reproduction_and_reproductive_isolation);
    CC_RUN_TEST(test_speciation_branching_and_abiogenesis_floor);
    CC_RUN_TEST(test_evolutionary_multithread_determinism);
    return cc_test::summary("test_genetics_and_speciation");
}
