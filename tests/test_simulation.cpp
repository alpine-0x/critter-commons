#include "test_framework.hpp"

#include "cc/simulation.hpp"
#include "cc/thread_pool.hpp"

#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void test_thread_pool_edge_cases() {
    cc::ThreadPool pool(6);
    CC_CHECK_EQ(pool.thread_count(), 6U);

    // Empty and single-item ranges.
    int touched = 0;
    pool.parallel_for(0, 0, 1, [&](size_t, size_t) { ++touched; });
    CC_CHECK_EQ(touched, 0);

    pool.parallel_for(5, 5, 1, [&](size_t, size_t) { ++touched; });
    CC_CHECK_EQ(touched, 0);

    // Reversed range (begin > end) must not invoke callback in either API.
    pool.parallel_for(12, 5, 1, [&](size_t, size_t) { ++touched; });
    pool.parallel_for_indexed(12, 5, 1, [&](uint32_t, size_t, size_t) { ++touched; });
    CC_CHECK_EQ(touched, 0);

    pool.parallel_for(0, 1, 1, [&](size_t b, size_t e) {
        CC_CHECK_EQ(b, 0U);
        CC_CHECK_EQ(e, 1U);
        ++touched;
    });
    CC_CHECK_EQ(touched, 1);

    // min_grain == 0 guard in both parallel_for and parallel_for_indexed.
    {
        std::vector<std::atomic<int>> grain0_visits(128);
        for (auto& v : grain0_visits) v.store(0, std::memory_order_relaxed);
        pool.parallel_for(0, 64, 0, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
                grain0_visits[i].fetch_add(1, std::memory_order_relaxed);
            }
        });
        pool.parallel_for_indexed(64, 128, 0, [&](uint32_t slot, size_t b, size_t e) {
            CC_CHECK(slot < pool.thread_count());
            for (size_t i = b; i < e; ++i) {
                grain0_visits[i].fetch_add(1, std::memory_order_relaxed);
            }
        });
        for (size_t i = 0; i < 128; ++i) {
            CC_CHECK_EQ(grain0_visits[i].load(std::memory_order_relaxed), 1);
        }
    }

    // Repeated stress bursts: every index visited exactly once.
    constexpr size_t kN = 10000;
    std::vector<std::atomic<int>> visits(kN);
    for (int iter = 0; iter < 25; ++iter) {
        for (size_t i = 0; i < kN; ++i) {
            visits[i].store(0, std::memory_order_relaxed);
        }
        pool.parallel_for(0, kN, 32, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                visits[i].fetch_add(1, std::memory_order_relaxed);
            }
        });
        for (size_t i = 0; i < kN; ++i) {
            CC_CHECK_EQ(visits[i].load(std::memory_order_relaxed), 1);
        }
    }

    // Nested parallel_for must not deadlock.
    std::atomic<int> nested_sum{0};
    pool.parallel_for(0, 64, 4, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
            pool.parallel_for(0, 8, 2, [&](size_t nb, size_t ne) {
                nested_sum.fetch_add(static_cast<int>(ne - nb), std::memory_order_relaxed);
            });
        }
    });
    CC_CHECK_EQ(nested_sum.load(), 64 * 8);

    // Exception propagation must not deadlock workers or corrupt subsequent calls.
    bool caught = false;
    try {
        pool.parallel_for(0, 1000, 10, [&](size_t b, size_t) {
            if (b >= 200 && b < 250) {
                throw std::runtime_error("intentional test exception");
            }
        });
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CC_CHECK(caught);

    // Pool remains usable after exception.
    std::atomic<int> after_exc{0};
    pool.parallel_for(0, 500, 10, [&](size_t b, size_t e) {
        after_exc.fetch_add(static_cast<int>(e - b), std::memory_order_relaxed);
    });
    CC_CHECK_EQ(after_exc.load(), 500);

    // Lvalue and const lvalue callables + alternating small/large worker counts (TSan stress).
    std::atomic<size_t> lval_sum{0};
    auto lvalue_fn = [&](size_t b, size_t e) {
        lval_sum.fetch_add(e - b, std::memory_order_relaxed);
    };
    const auto const_lvalue_fn = [&](size_t b, size_t e) {
        lval_sum.fetch_add(e - b, std::memory_order_relaxed);
    };
    size_t expected_sum = 0;
    for (int iter = 0; iter < 40; ++iter) {
        const size_t n = (iter % 3 == 0) ? 16U : ((iter % 3 == 1) ? 512U : 64U);
        if (iter % 2 == 0) {
            pool.parallel_for(0, n, 8, lvalue_fn);
        } else {
            pool.parallel_for(0, n, 8, const_lvalue_fn);
        }
        expected_sum += n;
    }
    CC_CHECK_EQ(lval_sum.load(), expected_sum);

    // parallel_for_indexed: disjoint per-slot accumulation & slot_idx in [0, thread_count()).
    {
        constexpr size_t kIdxN = 4096;
        std::vector<uint64_t> slot_sums(pool.thread_count(), 0ULL);
        std::vector<std::atomic<int>> idx_visits(kIdxN);
        std::atomic<uint32_t> bad_slots{0};
        for (auto& v : idx_visits) v.store(0, std::memory_order_relaxed);

        pool.parallel_for_indexed(0, kIdxN, 16, [&](uint32_t slot_idx, size_t b, size_t e) {
            if (slot_idx >= pool.thread_count()) {
                bad_slots.fetch_add(1U, std::memory_order_relaxed);
                return;
            }
            uint64_t local = 0ULL;
            for (size_t i = b; i < e; ++i) {
                idx_visits[i].fetch_add(1, std::memory_order_relaxed);
                local += static_cast<uint64_t>(i + 1U);
            }
            slot_sums[slot_idx] += local;
        });
        CC_CHECK_EQ(bad_slots.load(), 0U);
        uint64_t total_slot_sum = 0ULL;
        for (uint64_t s : slot_sums) {
            total_slot_sum += s;
        }
        CC_CHECK_EQ(total_slot_sum, static_cast<uint64_t>(kIdxN) * (kIdxN + 1ULL) / 2ULL);
        for (size_t i = 0; i < kIdxN; ++i) {
            CC_CHECK_EQ(idx_visits[i].load(std::memory_order_relaxed), 1);
        }

        // Exception propagation inside parallel_for_indexed + subsequent pool health.
        bool caught_idx = false;
        try {
            pool.parallel_for_indexed(0, 1000, 10, [&](uint32_t, size_t b, size_t) {
                if (b >= 300 && b < 350) {
                    throw std::runtime_error("indexed exception");
                }
            });
        } catch (const std::runtime_error&) {
            caught_idx = true;
        }
        CC_CHECK(caught_idx);

        std::atomic<size_t> post_idx_sum{0};
        pool.parallel_for_indexed(0, 200, 8, [&](uint32_t slot_idx, size_t b, size_t e) {
            if (slot_idx < pool.thread_count()) {
                post_idx_sum.fetch_add(e - b, std::memory_order_relaxed);
            }
        });
        CC_CHECK_EQ(post_idx_sum.load(), 200U);
    }

    // requested_threads == 1 (single-thread inline path) & requested_threads == 0 (auto).
    {
        cc::ThreadPool pool1(1);
        CC_CHECK_EQ(pool1.thread_count(), 1U);
        uint64_t sum1 = 0ULL;
        pool1.parallel_for(0, 100, 4, [&](size_t b, size_t e) {
            CC_CHECK_EQ(b, 0U);
            CC_CHECK_EQ(e, 100U);
            sum1 += (e - b);
        });
        CC_CHECK_EQ(sum1, 100ULL);
        pool1.parallel_for_indexed(0, 50, 0, [&](uint32_t slot_idx, size_t b, size_t e) {
            CC_CHECK_EQ(slot_idx, 0U);
            sum1 += (e - b);
        });
        CC_CHECK_EQ(sum1, 150ULL);

        bool caught1 = false;
        try {
            pool1.parallel_for_indexed(0, 10, 1, [&](uint32_t, size_t, size_t) {
                throw std::runtime_error("single-thread exception");
            });
        } catch (const std::runtime_error&) {
            caught1 = true;
        }
        CC_CHECK(caught1);

        cc::ThreadPool pool_auto(0);
        CC_CHECK(pool_auto.thread_count() >= 1U);
        std::atomic<size_t> auto_cnt{0};
        std::atomic<uint32_t> auto_bad{0};
        pool_auto.parallel_for_indexed(0, 256, 8, [&](uint32_t slot_idx, size_t b, size_t e) {
            if (slot_idx >= pool_auto.thread_count()) {
                auto_bad.fetch_add(1U, std::memory_order_relaxed);
            }
            auto_cnt.fetch_add(e - b, std::memory_order_relaxed);
        });
        CC_CHECK_EQ(auto_bad.load(), 0U);
        CC_CHECK_EQ(auto_cnt.load(), 256U);
    }
}

void verify_multithread_determinism(cc::Topology topology) {
    cc::WorldConfig base{};
    base.world_width = 768.0f;
    base.world_height = 768.0f;
    base.grid_width = 48;
    base.grid_height = 48;
    base.spatial_cell_size = 24.0f;
    base.topology = topology;
    base.seed = topology == cc::Topology::Toroidal ? 1337ULL : 7331ULL;
    base.max_entities = 2048;
    base.initial_entities = 600;
    base.determinism_mode = cc::DeterminismMode::StrictBitwise;
    base.rock_threshold = 0.65f;
    // Encourage active starvation deaths & grazing during test window to exercise Commit Phase churn!
    base.basal_energy_burn = 4.5f;
    base.graze_rate = 0.35f;
    base.dt = 1.0f / 30.0f;

    constexpr uint64_t kTicks = 120;

    base.num_threads = 1;
    cc::Simulation ref_sim(base);
    ref_sim.step_n(kTicks);
    const uint64_t ref_hash = ref_sim.compute_state_hash();
    const cc::SimStats ref_stats = ref_sim.compute_stats();

    // Ensure deaths actually occurred so despawn/detritus code paths were exercised!
    CC_CHECK(ref_stats.total_deaths > 0U);
    CC_CHECK(ref_stats.alive_entities > 0U);

    for (uint32_t tc : {1U, 2U, 4U, 8U, 12U}) {
        cc::WorldConfig cfg = base;
        cfg.num_threads = tc;
        cc::Simulation sim(cfg);
        sim.step_n(kTicks);

        CC_CHECK_EQ(sim.compute_state_hash(), ref_hash);
        CC_CHECK_EQ(sim.entities().count(), ref_sim.entities().count());
    }

    // Different seed must diverge.
    cc::WorldConfig diff_cfg = base;
    diff_cfg.seed += 1ULL;
    diff_cfg.num_threads = 4;
    cc::Simulation diff_sim(diff_cfg);
    diff_sim.step_n(kTicks);
    CC_CHECK(diff_sim.compute_state_hash() != ref_hash);
}

void test_determinism_across_threads_and_topologies() {
    verify_multithread_determinism(cc::Topology::Toroidal);
    verify_multithread_determinism(cc::Topology::Bounded);
}

void test_closed_system_matter_conservation_and_containment() {
    for (cc::Topology topo : {cc::Topology::Toroidal, cc::Topology::Bounded}) {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.topology = topo;
        cfg.seed = 9001ULL;
        cfg.num_threads = 4;
        cfg.max_entities = 1024;
        cfg.initial_entities = 350;
        cfg.rock_threshold = 0.64f;
        cfg.basal_energy_burn = 5.0f;
        cfg.graze_rate = 0.4f;
        cfg.dt = 0.05f;

        cc::Simulation sim(cfg);
        const cc::SimStats s0 = sim.compute_stats();
        CC_CHECK(s0.total_matter > 0.0);

        sim.step_n(150);

        const cc::SimStats s1 = sim.compute_stats();
        CC_CHECK(s1.total_deaths > 0U);

        // Total closed-system matter (nutrients + plants + detritus + living entity biomass) is conserved!
        const double rel_err = std::abs(s1.total_matter - s0.total_matter) / s0.total_matter;
        CC_CHECK(rel_err < 1e-4);

        // Verify containment: no living entity inside rocks, and all coordinates finite and in-bounds.
        const auto& pool = sim.entities();
        for (uint32_t i = 0; i < pool.count(); ++i) {
            CC_CHECK(std::isfinite(pool.x[i]) && std::isfinite(pool.y[i]));
            CC_CHECK(std::isfinite(pool.vx[i]) && std::isfinite(pool.vy[i]));
            CC_CHECK(pool.x[i] >= 0.0f && pool.x[i] < cfg.world_width);
            CC_CHECK(pool.y[i] >= 0.0f && pool.y[i] < cfg.world_height);
            CC_CHECK(!sim.fields().is_rock_at(pool.x[i], pool.y[i]));
        }
    }
}

void test_empty_single_and_invalid_config() {
    // Zero entities.
    cc::WorldConfig empty_cfg{};
    empty_cfg.world_width = 256.0f;
    empty_cfg.world_height = 256.0f;
    empty_cfg.grid_width = 16;
    empty_cfg.grid_height = 16;
    empty_cfg.initial_entities = 0;
    empty_cfg.max_entities = 64;
    empty_cfg.num_threads = 4;

    cc::Simulation empty_sim(empty_cfg);
    empty_sim.step_n(20);
    CC_CHECK_EQ(empty_sim.entities().count(), 0U);
    CC_CHECK_EQ(empty_sim.tick(), 20ULL);

    // Single entity.
    empty_cfg.initial_entities = 1;
    cc::Simulation single_sim(empty_cfg);
    single_sim.step_n(20);
    CC_CHECK_EQ(single_sim.tick(), 20ULL);

    // Invalid config throws std::invalid_argument.
    cc::WorldConfig bad_cfg{};
    bad_cfg.world_width = -10.0f;
    bool threw = false;
    try {
        cc::Simulation bad_sim(bad_cfg);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CC_CHECK(threw);

    // NaN and overflow configs must fail validation.
    cc::WorldConfig nan_cfg{};
    nan_cfg.initial_dissolved_nutrient = std::numeric_limits<float>::quiet_NaN();
    CC_CHECK(nan_cfg.validate().has_value());

    cc::WorldConfig tiny_cell_cfg{};
    tiny_cell_cfg.spatial_cell_size = 1e-4f;
    CC_CHECK(tiny_cell_cfg.validate().has_value());
}

void test_3d_presets_origins_habitat_stats_and_determinism() {
    const std::vector<cc::MapPreset> presets = {
        cc::MapPreset::Archipelago,
        cc::MapPreset::RiverDelta,
        cc::MapPreset::VolcanicAtoll,
        cc::MapPreset::AlpineLakes,
        cc::MapPreset::CanyonOasis,
    };

    for (cc::MapPreset preset : presets) {
        for (cc::StartOrigin origin : {cc::StartOrigin::MultiHabitat, cc::StartOrigin::AquaticOrigin}) {
            cc::WorldConfig base{};
            base.world_width = 768.0f;
            base.world_height = 768.0f;
            base.grid_width = 48;
            base.grid_height = 48;
            base.spatial_cell_size = 32.0f;
            base.topology = cc::Topology::Bounded;
            base.map_preset = preset;
            base.start_origin = origin;
            base.seed = 3000ULL + static_cast<uint64_t>(preset) * 37ULL + static_cast<uint64_t>(origin);
            base.max_entities = 512;
            base.initial_entities = 120;
            base.determinism_mode = cc::DeterminismMode::StrictBitwise;
            base.dt = 1.0f / 60.0f;

            base.num_threads = 1;
            cc::Simulation ref(base);
            const cc::SimStats s0 = ref.compute_stats();
            CC_CHECK_EQ(s0.habitat_aquatic + s0.habitat_amphibious + s0.habitat_terrestrial, s0.alive_entities);
            if (origin == cc::StartOrigin::AquaticOrigin) {
                CC_CHECK_EQ(s0.habitat_aquatic, s0.alive_entities);
                CC_CHECK_EQ(s0.habitat_terrestrial, 0U);
            } else {
                CC_CHECK(s0.habitat_aquatic > 0U);
                CC_CHECK(s0.habitat_amphibious > 0U);
                CC_CHECK(s0.habitat_terrestrial > 0U);
            }

            ref.step_n(45);
            const uint64_t ref_hash = ref.compute_state_hash();
            const cc::SimStats s1 = ref.compute_stats();
            CC_CHECK_EQ(s1.habitat_aquatic + s1.habitat_amphibious + s1.habitat_terrestrial, s1.alive_entities);
            CC_CHECK(std::abs(s1.total_matter - s0.total_matter) / std::max(s0.total_matter, 1.0) < 1e-4);

            // Finite 3D state invariants for every living creature.
            const auto& pool = ref.entities();
            for (uint32_t i = 0; i < pool.count(); ++i) {
                CC_CHECK(std::isfinite(pool.x[i]) && std::isfinite(pool.y[i]) && std::isfinite(pool.z[i]));
                CC_CHECK(std::isfinite(pool.vx[i]) && std::isfinite(pool.vy[i]) && std::isfinite(pool.vz[i]));
                CC_CHECK(std::isfinite(pool.pitch[i]) && std::isfinite(pool.roll[i]));
                CC_CHECK(pool.oxygen[i] >= 0.0f && pool.oxygen[i] <= 1.0f);
                CC_CHECK(pool.hydration[i] >= 0.0f && pool.hydration[i] <= 1.0f);
            }

            // Cross-thread bitwise determinism (1 vs 4 threads) on every preset & origin!
            cc::WorldConfig mt_cfg = base;
            mt_cfg.num_threads = 4;
            cc::Simulation mt_sim(mt_cfg);
            mt_sim.step_n(45);
            CC_CHECK_EQ(mt_sim.compute_state_hash(), ref_hash);
        }
    }
}

void test_ecosystem_sustains_population_and_reproduction() {
    // High-density MultiHabitat world (equivalent to ~1,600 entities on 2048x2048) over 2 full day/night cycles.
    cc::WorldConfig cfg{};
    cfg.world_width = 1024.0f;
    cfg.world_height = 1024.0f;
    cfg.grid_width = 64;
    cfg.grid_height = 64;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Bounded;
    cfg.map_preset = cc::MapPreset::Archipelago;
    cfg.start_origin = cc::StartOrigin::MultiHabitat;
    cfg.seed = 4242ULL;
    cfg.num_threads = 4;
    cfg.max_entities = 4096;
    cfg.initial_entities = 400;
    cfg.dt = 1.0f / 60.0f;

    cc::Simulation sim(cfg);
    const cc::SimStats s0 = sim.compute_stats();
    sim.step_n(3600);
    const cc::SimStats s1 = sim.compute_stats();

    CC_CHECK(s1.alive_entities >= 150U);
    const uint64_t total_births = s1.total_asexual_births + s1.total_sexual_births + s1.total_spores_launched;
    CC_CHECK(total_births >= 50U);
    CC_CHECK(s1.max_generation >= 2U);
    CC_CHECK(s1.extant_species >= 3U);

    // Dissolved nutrients must remain recycled and available (no plant-only lock-up).
    const double mean_nutr = s1.dissolved_nutrient / static_cast<double>(cfg.grid_width * cfg.grid_height);
    CC_CHECK(mean_nutr > 0.25);

    // Strict closed-system matter conservation.
    const double rel_err = std::abs(s1.total_matter - s0.total_matter) / std::max(s0.total_matter, 1.0);
    CC_CHECK(rel_err < 1e-4);

    // Verify world-area carrying-capacity scaling: 4x world area yields ~4x initial matter & plant stocks
    // both when grid resolution scales with world size and when grid_width/height stays fixed.
    cc::WorldConfig small_cfg{};
    small_cfg.world_width = 1024.0f;
    small_cfg.world_height = 1024.0f;
    small_cfg.grid_width = 64;
    small_cfg.grid_height = 64;
    small_cfg.initial_entities = 0;

    cc::WorldConfig big_fine = small_cfg;
    big_fine.world_width = 2048.0f;
    big_fine.world_height = 2048.0f;
    big_fine.grid_width = 128;
    big_fine.grid_height = 128;

    cc::WorldConfig big_coarse = small_cfg;
    big_coarse.world_width = 2048.0f;
    big_coarse.world_height = 2048.0f;
    big_coarse.grid_width = 64;
    big_coarse.grid_height = 64;

    cc::FieldGrid g_small, g_big_fine, g_big_coarse;
    g_small.init(small_cfg);
    g_big_fine.init(big_fine);
    g_big_coarse.init(big_coarse);

    const auto m_small = g_small.compute_matter_summary();
    const auto m_big_fine = g_big_fine.compute_matter_summary();
    const auto m_big_coarse = g_big_coarse.compute_matter_summary();

    CC_CHECK_NEAR(m_big_fine.dissolved_nutrient / m_small.dissolved_nutrient, 4.0, 1e-3);
    CC_CHECK_NEAR(m_big_coarse.dissolved_nutrient / m_small.dissolved_nutrient, 4.0, 1e-3);
    CC_CHECK(m_big_fine.plant_biomass > m_small.plant_biomass * 3.5);
    CC_CHECK(m_big_coarse.plant_biomass > m_small.plant_biomass * 3.5);
}

void test_milestone_c_world_objects_carrying_shelter_and_conservation() {
    auto make_flat_arena = [](uint64_t seed) {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = seed;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 2;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.abiogenesis_floor = 0;
        cfg.enable_micro_fauna = false;
        cfg.enable_world_objects = true;
        cfg.max_world_objects = 256;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 20.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.initial_plant_biomass = 0.0f;
        cfg.initial_dissolved_nutrient = 2.0f;
        cfg.plant_growth_rate = 0.0f;
        cfg.egg_incubation_ticks = 40U;
        cfg.carcass_decay_rate = 0.12f;
        cfg.dt = 1.0f / 60.0f;
        return cfg;
    };

    // A. Carcass spawn on death, Mouth scavenging, conservative decay -> strict matter conservation.
    {
        auto cfg = make_flat_arena(71001ULL);
        cc::Simulation sim(cfg);

        cc::EntitySpawnDesc prey{};
        prey.x = 200.0f;
        prey.y = 200.0f;
        prey.z = sim.fields().sample_height(200.0f, 200.0f) + 3.0f;
        prey.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        prey.use_blueprint = true;
        prey.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
        prey.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
        prey.initial_energy_ratio = 0.6f;
        const cc::EntityHandle h_prey = sim.spawn_entity(prey);
        CC_CHECK(h_prey.is_valid());
        const uint32_t prey_idx = sim.entities().resolve_dense(h_prey);
        const float prey_bio = sim.entities().biomass[prey_idx];
        CC_CHECK(prey_bio > 0.2f);

        cc::EntitySpawnDesc scav{};
        scav.x = 204.0f;
        scav.y = 200.0f;
        scav.z = sim.fields().sample_height(204.0f, 200.0f) + 3.0f;
        scav.yaw = cc::kPi; // facing prey
        scav.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        scav.use_blueprint = true;
        scav.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        scav.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        scav.initial_energy_ratio = 0.45f;
        const cc::EntityHandle h_scav = sim.spawn_entity(scav);
        CC_CHECK(h_scav.is_valid());

        const double matter_0 = sim.compute_stats().total_matter;
        // Zero Core segment HP & energy on prey so it cannot regenerate before Step 2E death -> drops a Carcass.
        sim.entities_mut().energy[prey_idx] = 0.0f;
        sim.entities_mut().body[prey_idx].segment_hp[0] = 0.0f;
        sim.entities_mut().body[prey_idx].total_hp = 0.0f;
        sim.entities_mut().hp[prey_idx] = 0.0f;
        sim.step();

        const cc::SimStats st_after_death = sim.compute_stats();
        CC_CHECK_EQ(st_after_death.total_carcasses_spawned, 1ULL);
        CC_CHECK_EQ(st_after_death.carcass_count, 1U);
        CC_CHECK(st_after_death.world_objects_biomass > 0.1f);
        CC_CHECK(std::abs(st_after_death.total_matter - matter_0) < 1e-3);

        // Position scavenger mouth directly at carcass and eat it.
        const uint32_t sc_idx = sim.entities().resolve_dense(h_scav);
        sim.entities_mut().x[sc_idx] = sim.world_objects().x[0] + 2.0f;
        sim.entities_mut().y[sc_idx] = sim.world_objects().y[0];
        sim.entities_mut().z[sc_idx] = sim.world_objects().z[0];
        sim.entities_mut().actuators[sc_idx].ingest = 1.0f;
        const float energy_before = sim.entities().energy[sc_idx];
        const float carcass_bio_before = sim.world_objects().biomass[0];

        sim.step_n(12);
        const uint32_t sc_idx2 = sim.entities().resolve_dense(h_scav);
        CC_CHECK(sim.entities().energy[sc_idx2] > energy_before);
        CC_CHECK(sim.world_objects().empty() || sim.world_objects().biomass[0] < carcass_bio_before);
        CC_CHECK(std::abs(sim.compute_stats().total_matter - matter_0) < 1e-3);

        // Stop scavenging and accelerate decay until carcass disappears cleanly into detritus + nutrient.
        sim.entities_mut().actuators[sc_idx2].ingest = 0.0f;
        sim.entities_mut().x[sc_idx2] = 400.0f;
        sim.step_n(900);
        const cc::SimStats st_decayed = sim.compute_stats();
        CC_CHECK(std::abs(st_decayed.total_matter - matter_0) < 1e-3);
        CC_CHECK(st_decayed.world_objects_biomass < carcass_bio_before);
    }

    // B. Oviparous Egg laying, brooding/shelter incubation boost, empty-pool hatching, kin safety & predation.
    {
        auto cfg = make_flat_arena(71002ULL);
        cfg.repro_min_age_ticks = 0;
        cfg.repro_cooldown_ticks = 10;
        cfg.repro_min_energy = 10.0f;
        cfg.egg_incubation_ticks = 45U;
        cc::Simulation sim(cfg);

        cc::EntitySpawnDesc mom{};
        mom.x = 240.0f;
        mom.y = 240.0f;
        mom.z = sim.fields().sample_height(240.0f, 240.0f) + 3.0f;
        mom.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        mom.use_blueprint = true;
        mom.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        mom.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        mom.traits.oviparity = 0.92f;
        mom.traits.parental_care = 0.85f;
        mom.initial_energy_ratio = 0.98f;
        const cc::EntityHandle h_mom = sim.spawn_entity(mom);
        CC_CHECK(h_mom.is_valid());
        const uint32_t m_idx = sim.entities().resolve_dense(h_mom);
        sim.entities_mut().biomass[m_idx] = sim.entities().body[m_idx].living_biomass + 1.5f;
        sim.entities_mut().energy[m_idx] = sim.entities().max_energy[m_idx];
        sim.entities_mut().actuators[m_idx].want_reproduce_asexual = true;
        sim.entities_mut().actuators[m_idx].ingest = 1.0f; // Kin mom must NOT eat her own egg!

        const double matter_0 = sim.compute_stats().total_matter;
        sim.step();

        const cc::SimStats st_laid = sim.compute_stats();
        CC_CHECK_EQ(st_laid.total_eggs_laid, 1ULL);
        CC_CHECK_EQ(st_laid.egg_count, 1U);
        CC_CHECK_EQ(st_laid.alive_entities, 1U); // Egg laid, NOT immediate live birth!
        CC_CHECK(std::abs(st_laid.total_matter - matter_0) < 1e-3);
        CC_CHECK((sim.world_objects().flags[0] & cc::kWorldObjectFlagHasGenome) != 0U);

        // Step 5 ticks with mom right beside her egg with ingest=1.0: mom must NOT eat her own egg,
        // and brooding must advance incubation faster than base rate.
        sim.entities_mut().actuators[sim.entities().resolve_dense(h_mom)].want_reproduce_asexual = false;
        sim.step_n(5);
        CC_CHECK_EQ(sim.compute_stats().total_eggs_eaten, 0ULL);
        CC_CHECK_EQ(sim.compute_stats().egg_count, 1U);
        const float brooded_prog = sim.world_objects().incubation_progress[0];
        CC_CHECK(brooded_prog > (5.0f / 45.0f) * 1.15f); // Brooding boost verified!

        // Empty-pool edge case: remove mom completely (pool_.count() == 0) and verify egg STILL hatches!
        const uint64_t mom_id = sim.entities().id[sim.entities().resolve_dense(h_mom)];
        CC_CHECK(sim.kill_entity_by_id(mom_id));
        CC_CHECK_EQ(sim.entities().count(), 0U);
        const double matter_post_kill = sim.compute_stats().total_matter;

        sim.step_n(60);
        const cc::SimStats st_hatched = sim.compute_stats();
        CC_CHECK_EQ(st_hatched.total_eggs_hatched, 1ULL);
        CC_CHECK_EQ(st_hatched.egg_count, 0U);
        CC_CHECK_EQ(st_hatched.alive_entities, 1U);
        CC_CHECK(std::abs(st_hatched.total_matter - matter_post_kill) < 1e-3);

        // Non-kin egg predation: spawn a new egg and a hungry unrelated predator next to it.
        cc::WorldObjectDesc egg_d{};
        egg_d.kind = cc::ObjectKind::Egg;
        egg_d.x = 300.0f;
        egg_d.y = 300.0f;
        egg_d.z = sim.fields().sample_height(300.0f, 300.0f) + 2.0f;
        egg_d.radius = 2.0f;
        egg_d.biomass = 0.28f;
        egg_d.energy = 25.0f;
        egg_d.species_id = 99U;
        egg_d.family_id = 999U;
        egg_d.max_age_ticks = 600U;
        cc::Genome egg_g = sim.extract_genome(0U);
        const cc::WorldObjectHandle h_egg = sim.world_objects_mut().spawn(egg_d, &egg_g);
        CC_CHECK(h_egg.is_valid());
        sim.world_objects_mut().rebuild_spatial_grid(sim.config());

        cc::EntitySpawnDesc pred{};
        pred.x = 302.0f;
        pred.y = 300.0f;
        pred.z = egg_d.z;
        pred.yaw = cc::kPi;
        pred.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        pred.use_blueprint = true;
        pred.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::RaptorialPredator));
        pred.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::RaptorialPredator));
        pred.traits.diet = 0.95f;
        pred.initial_energy_ratio = 0.45f;
        const cc::EntityHandle h_pred = sim.spawn_entity(pred);
        CC_CHECK(h_pred.is_valid());
        sim.entities_mut().actuators[sim.entities().resolve_dense(h_pred)].ingest = 1.0f;

        const double matter_pred0 = sim.compute_stats().total_matter;
        sim.step_n(20);
        const cc::SimStats st_pred = sim.compute_stats();
        CC_CHECK(st_pred.total_eggs_eaten >= 1ULL);
        CC_CHECK(!sim.world_objects().is_alive(h_egg));
        CC_CHECK(std::abs(st_pred.total_matter - matter_pred0) < 1e-3);
    }

    // C & D. FoodCache hoarding + Grip LatchType::CarryObject pickup, drag penalty, drop & carrier death.
    {
        auto cfg = make_flat_arena(71003ULL);
        cc::Simulation sim(cfg);

        // Spawn twin scavengers with Grip: Twin A carries a heavy Carcass, Twin B moves unencumbered.
        auto spawn_twin = [&](float y_pos) {
            cc::EntitySpawnDesc d{};
            d.x = 180.0f;
            d.y = y_pos;
            d.z = sim.fields().sample_height(180.0f, y_pos) + 3.0f;
            d.yaw = 0.0f;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            d.use_blueprint = true;
            d.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
            d.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
            d.initial_energy_ratio = 0.95f;
            return sim.spawn_entity(d);
        };
        const cc::EntityHandle h_a = spawn_twin(180.0f);
        const cc::EntityHandle h_b = spawn_twin(320.0f);
        CC_CHECK(h_a.is_valid() && h_b.is_valid());

        // Place a haulable Carcass right at Twin A's Grip tip.
        const uint32_t ia = sim.entities().resolve_dense(h_a);
        cc::WorldObjectDesc obj{};
        obj.kind = cc::ObjectKind::Carcass;
        obj.x = sim.entities().x[ia] + 4.0f;
        obj.y = sim.entities().y[ia];
        obj.z = sim.entities().z[ia];
        obj.radius = 2.2f;
        obj.biomass = 0.75f;
        obj.energy = 60.0f;
        obj.max_age_ticks = 3600U;
        const cc::WorldObjectHandle h_obj = sim.world_objects_mut().spawn(obj, nullptr);
        CC_CHECK(h_obj.is_valid());
        sim.world_objects_mut().rebuild_spatial_grid(sim.config());

        const uint32_t ib = sim.entities().resolve_dense(h_b);
        sim.entities_mut().actuators[ia].carry = 0.95f;
        sim.entities_mut().actuators[ia].gait_drive = 1.0f;
        sim.entities_mut().actuators[ib].carry = 0.0f;
        sim.entities_mut().actuators[ib].gait_drive = 1.0f;

        sim.step_n(60);
        const uint32_t ia2 = sim.entities().resolve_dense(h_a);
        const uint32_t ib2 = sim.entities().resolve_dense(h_b);
        CC_CHECK(sim.entities().latch_type[ia2] == cc::LatchType::CarryObject);
        CC_CHECK(sim.entities().carried_object_handle[ia2] == h_obj);
        const uint32_t od = sim.world_objects().resolve_dense(h_obj);
        CC_CHECK(od != cc::WorldObjectHandle::kInvalidSlot);
        CC_CHECK((sim.world_objects().flags[od] & cc::kWorldObjectFlagCarried) != 0U);
        // Object must have moved forward along with Twin A!
        CC_CHECK(sim.world_objects().x[od] > obj.x + 2.0f);
        // Carrying heavy payload must incur realistic mass/drag slowdown vs unencumbered Twin B!
        CC_CHECK(sim.entities().x[ia2] < sim.entities().x[ib2]);

        // Release when carry actuator drops below 0.40.
        sim.entities_mut().actuators[ia2].carry = 0.0f;
        sim.step();
        CC_CHECK(sim.entities().latch_type[sim.entities().resolve_dense(h_a)] == cc::LatchType::None);
        CC_CHECK(!sim.entities().carried_object_handle[sim.entities().resolve_dense(h_a)].is_valid());
        const uint32_t od_rel = sim.world_objects().resolve_dense(h_obj);
        CC_CHECK(od_rel != cc::WorldObjectHandle::kInvalidSlot);
        CC_CHECK((sim.world_objects().flags[od_rel] & cc::kWorldObjectFlagCarried) == 0U);

        // Re-pick up and kill carrier -> object must be cleanly released with no dangling carrier handle!
        sim.entities_mut().actuators[sim.entities().resolve_dense(h_a)].carry = 0.95f;
        sim.entities_mut().actuators[sim.entities().resolve_dense(h_a)].gait_drive = 0.0f;
        sim.step();
        CC_CHECK(sim.entities().latch_type[sim.entities().resolve_dense(h_a)] == cc::LatchType::CarryObject);
        const uint64_t id_a = sim.entities().id[sim.entities().resolve_dense(h_a)];
        CC_CHECK(sim.kill_entity_by_id(id_a));
        const uint32_t od_dead = sim.world_objects().resolve_dense(h_obj);
        CC_CHECK(od_dead != cc::WorldObjectHandle::kInvalidSlot);
        CC_CHECK((sim.world_objects().flags[od_dead] & cc::kWorldObjectFlagCarried) == 0U);

        // FoodCache hoarding: give Twin B surplus biomass, share_care & carry, then measure closed-system matter.
        const uint32_t ib3 = sim.entities().resolve_dense(h_b);
        sim.entities_mut().biomass[ib3] = sim.entities().body[ib3].living_biomass + 1.0f;
        sim.entities_mut().actuators[ib3].share_care = 0.85f;
        sim.entities_mut().actuators[ib3].carry = 0.80f;
        sim.entities_mut().actuators[ib3].gait_drive = 0.0f;
        const double matter_cache0 = sim.compute_stats().total_matter;
        sim.step_n(95);
        const cc::SimStats st_cache = sim.compute_stats();
        CC_CHECK(st_cache.food_cache_count >= 1U);
        CC_CHECK(std::abs(st_cache.total_matter - matter_cache0) < 1e-3);
    }

    // E. Canopy Shelter conceals ground target from aerial predator vision (up to -55% range).
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = cc::MapPreset::RiverDelta;
        cfg.seed = 314159ULL;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 1;
        cfg.max_entities = 32;
        cfg.initial_entities = 0;
        cfg.abiogenesis_floor = 0;
        cfg.enable_micro_fauna = false;
        cfg.sea_level = 0.35f;
        cfg.terrain_height_scale = 80.0f;
        cfg.eye_vision_range = 120.0f;
        cfg.dt = 1.0f / 60.0f;

        cc::Simulation sim(cfg);
        // Find a high-shelter Forest cell and a low-shelter open land cell.
        float forest_x = -1.0f, forest_y = -1.0f, open_x = -1.0f, open_y = -1.0f;
        for (uint32_t y = 4; y + 4 < sim.fields().height(); ++y) {
            for (uint32_t x = 4; x + 4 < sim.fields().width(); ++x) {
                const float wx = (static_cast<float>(x) + 0.5f) * sim.fields().cell_width();
                const float wy = (static_cast<float>(y) + 0.5f) * sim.fields().cell_height();
                if (sim.fields().is_rock_at(wx, wy)) continue;
                const float sh = sim.fields().sample_shelter(wx, wy);
                if (forest_x < 0.0f && sh >= 0.65f) {
                    forest_x = wx;
                    forest_y = wy;
                } else if (open_x < 0.0f && sh <= 0.08f &&
                           sim.fields().sample_water_depth(wx, wy) < -2.0f) {
                    open_x = wx;
                    open_y = wy;
                }
            }
        }
        CC_CHECK(forest_x > 0.0f && open_x > 0.0f);

        auto test_aerial_detection = [&](float tx, float ty, float dist_xy) -> bool {
            cc::Simulation s(cfg);
            const float tz = s.fields().sample_height(tx, ty);
            cc::EntitySpawnDesc prey{};
            prey.x = tx;
            prey.y = ty;
            prey.z = tz + 2.0f;
            prey.species_id = 1U;
            prey.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            prey.use_blueprint = true;
            prey.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
            prey.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
            prey.traits.pattern_type = 0U; // Solid pattern (isolate pure shelter cover effect)
            prey.color_r = 0.98f;
            prey.color_g = 0.05f;
            prey.color_b = 0.95f; // High-contrast magenta against all terrain biomes
            prey.use_traits_color = false;
            (void)s.spawn_entity(prey);

            const float hx = (tx >= dist_xy + 16.0f) ? (tx - dist_xy) : (tx + dist_xy);
            float max_mid_h = std::max(tz, s.fields().sample_height(hx, ty));
            for (int k = 1; k < 8; ++k) {
                const float u = static_cast<float>(k) / 8.0f;
                max_mid_h = std::max(max_mid_h, s.fields().sample_height(hx + u * (tx - hx), ty));
            }
            cc::EntitySpawnDesc hawk{};
            hawk.x = hx;
            hawk.y = ty;
            hawk.z = max_mid_h + 24.0f;
            hawk.species_id = 2U;
            const float dx_hp = tx - hawk.x;
            const float dz_hp = prey.z - hawk.z;
            hawk.yaw = (dx_hp >= 0.0f) ? 0.0f : cc::kPi;
            // In cc::Quat::from_euler_yxz, negative pitch tilts +X nose downward (-Z).
            hawk.pitch = std::atan2(dz_hp, std::max(std::abs(dx_hp), 1.0f));
            hawk.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            hawk.use_blueprint = true;
            hawk.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::AerialRaptor));
            hawk.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::AerialRaptor));
            const cc::EntityHandle hh = s.spawn_entity(hawk);
            s.step();
            const uint32_t hi = s.entities().resolve_dense(hh);
            return s.entities().vision[hi].primary.target_class == cc::VisionTargetClass::Creature;
        };

        // At 68 units horizontal (~72 units 3D), aerial raptor detects the open-ground prey clearly,
        // whereas Forest canopy shelter (-55% vs aerial predators) conceals it!
        CC_CHECK(test_aerial_detection(open_x, open_y, 68.0f));
        CC_CHECK(!test_aerial_detection(forest_x, forest_y, 68.0f));
    }

    // F. 1,000-tick closed-system matter conservation (including WorldObjects) in StrictBitwise AND FastParallel!
    for (cc::DeterminismMode mode : {cc::DeterminismMode::StrictBitwise, cc::DeterminismMode::FastParallel}) {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Toroidal;
        cfg.map_preset = cc::MapPreset::Archipelago;
        cfg.seed = 909192ULL;
        cfg.determinism_mode = mode;
        cfg.num_threads = 4;
        cfg.max_entities = 512;
        cfg.initial_entities = 140;
        cfg.abiogenesis_floor = 0; // Closed system!
        cfg.enable_world_objects = true;
        cfg.max_world_objects = 512;
        cfg.tide_amplitude = 1.8f;
        cfg.tide_period_ticks = 400ULL;
        cfg.egg_incubation_ticks = 120U;
        cfg.carcass_decay_rate = 0.08f;
        cfg.dt = 1.0f / 30.0f;

        cc::Simulation sim(cfg);
        const cc::SimStats s0 = sim.compute_stats();
        sim.step_n(1000);
        const cc::SimStats s1 = sim.compute_stats();

        const double rel_err = std::abs(s1.total_matter - s0.total_matter) / std::max(s0.total_matter, 1.0);
        CC_CHECK(rel_err < 1e-4);
        // Verify WorldObjects actively participated (carcasses and/or eggs created during the 1000-tick run).
        CC_CHECK(s1.total_carcasses_spawned + s1.total_eggs_laid > 0ULL);
    }

    // G. Regression tests: simultaneous multi-predator egg raid (no double-counting + parent alarm in
    //    StrictBitwise & FastParallel), shadowed feeding (closer own egg must not block eating carcass),
    //    god-mode mutate_entity_by_id releasing CarryObject, pool-full saturation conservation, and
    //    thermodynamic 50% Core HP on hatched eggs.
    for (cc::DeterminismMode mode : {cc::DeterminismMode::StrictBitwise, cc::DeterminismMode::FastParallel}) {
        auto cfg = make_flat_arena(77100ULL + static_cast<uint64_t>(mode));
        cfg.determinism_mode = mode;
        cfg.num_threads = 4;
        cfg.enable_social = true;
        cfg.graze_rate = 12.0f; // Fast bites so multiple predators simultaneously cross 0.12f on same tick!
        cc::Simulation sim(cfg);

        // Spawn parent watching over its egg.
        cc::EntitySpawnDesc mom{};
        mom.x = 220.0f;
        mom.y = 220.0f;
        mom.z = sim.fields().sample_height(220.0f, 220.0f) + 3.0f;
        mom.species_id = 10U;
        mom.family_id = 100U;
        mom.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        mom.use_blueprint = true;
        mom.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        mom.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        mom.initial_energy_ratio = 0.7f;
        const cc::EntityHandle h_mom = sim.spawn_entity(mom);
        CC_CHECK(h_mom.is_valid());

        cc::WorldObjectDesc egg{};
        egg.kind = cc::ObjectKind::Egg;
        egg.x = 260.0f;
        egg.y = 220.0f;
        egg.z = sim.fields().sample_height(260.0f, 220.0f) + 2.0f;
        egg.radius = 2.0f;
        egg.biomass = 0.28f;
        egg.energy = 20.0f;
        egg.species_id = 10U;
        egg.family_id = 100U;
        egg.parent_id = sim.entities().id[sim.entities().resolve_dense(h_mom)];
        egg.parent_handle = h_mom;
        egg.max_age_ticks = 600U;
        cc::Genome eg = sim.extract_genome(sim.entities().resolve_dense(h_mom));
        const cc::WorldObjectHandle h_egg = sim.world_objects_mut().spawn(egg, &eg);
        CC_CHECK(h_egg.is_valid());

        // Spawn 4 hungry unrelated predators surrounding the SINGLE egg and biting simultaneously!
        for (int p = 0; p < 4; ++p) {
            cc::EntitySpawnDesc pred{};
            pred.x = 260.0f + ((p & 1) ? 2.0f : -2.0f);
            pred.y = 220.0f + ((p & 2) ? 2.0f : -2.0f);
            pred.z = egg.z;
            pred.species_id = 20U + static_cast<uint32_t>(p);
            pred.family_id = 200U + static_cast<uint32_t>(p);
            pred.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            pred.use_blueprint = true;
            pred.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::RaptorialPredator));
            pred.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::RaptorialPredator));
            pred.traits.diet = 0.90f;
            pred.initial_energy_ratio = 0.25f;
            const auto hp = sim.spawn_entity(pred);
            CC_CHECK(hp.is_valid());
            sim.entities_mut().actuators[sim.entities().resolve_dense(hp)].ingest = 1.0f;
        }

        const double m0 = sim.compute_stats().total_matter;
        sim.step_n(4);
        const cc::SimStats st = sim.compute_stats();
        CC_CHECK(!sim.world_objects().is_alive(h_egg));
        // Exactly ONE egg was eaten — never double-counted even with 4 concurrent predators!
        CC_CHECK_EQ(st.total_eggs_eaten, 1ULL);
        CC_CHECK(std::abs(st.total_matter - m0) < 1e-3);
        // Parent must be alarmed in BOTH StrictBitwise and FastParallel!
        const uint32_t mi = sim.entities().resolve_dense(h_mom);
        CC_CHECK(mi != cc::EntityHandle::kInvalidSlot);
        if (mi != cc::EntityHandle::kInvalidSlot) {
            CC_CHECK(sim.entities().alarm_level[mi] > 0.5f);
            CC_CHECK(sim.entities().pack_target_timer[mi] > 0U);
        }
    }

    // H. Shadowed & non-AI tick Mouth feeding + mutate_entity_by_id releasing CarryObject +
    //    thermodynamic 50% Core HP on hatched eggs + pool-full saturation conservation.
    {
        auto cfg = make_flat_arena(77200ULL);
        cfg.perception_stride_ticks = 8; // Ensure non-AI ticks are exercised!
        cfg.max_world_objects = 3;       // Small pool to exercise saturation fallback too!
        cfg.egg_incubation_ticks = 20U;
        cc::Simulation sim(cfg);

        cc::EntitySpawnDesc scav{};
        scav.x = 250.0f;
        scav.y = 250.0f;
        scav.z = sim.fields().sample_height(250.0f, 250.0f) + 3.0f;
        scav.species_id = 31U;
        scav.family_id = 310U;
        scav.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        scav.use_blueprint = true;
        scav.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        scav.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        scav.initial_energy_ratio = 0.35f;
        const cc::EntityHandle h_sc = sim.spawn_entity(scav);
        const uint32_t si0 = sim.entities().resolve_dense(h_sc);
        const uint64_t sc_id = sim.entities().id[si0];
        const cc::Genome eg = sim.extract_genome(si0);

        // Place own Egg CLOSER (1.0 unit away) and Carcass FARTHER (4.0 units away) —
        // closer inedible own egg must NOT shadow the edible carcass!
        cc::WorldObjectDesc own_egg{};
        own_egg.kind = cc::ObjectKind::Egg;
        own_egg.x = 251.0f;
        own_egg.y = 250.0f;
        own_egg.z = scav.z;
        own_egg.radius = 1.8f;
        own_egg.biomass = 0.35f;
        own_egg.energy = 12.0f;
        own_egg.species_id = 31U;
        own_egg.family_id = 310U;
        own_egg.parent_id = sc_id;
        own_egg.parent_handle = h_sc;
        own_egg.max_age_ticks = 400U;
        const auto h_own_egg = sim.world_objects_mut().spawn(own_egg, &eg);
        CC_CHECK(h_own_egg.is_valid());

        cc::WorldObjectDesc carc{};
        carc.kind = cc::ObjectKind::Carcass;
        carc.x = 254.0f;
        carc.y = 250.0f;
        carc.z = scav.z;
        carc.radius = 2.5f;
        carc.biomass = 0.80f;
        carc.energy = 15.0f;
        carc.max_age_ticks = 2000U;
        const auto h_carc = sim.world_objects_mut().spawn(carc, nullptr);
        CC_CHECK(h_carc.is_valid());

        sim.entities_mut().actuators[si0].ingest = 1.0f;
        const float e_before = sim.entities().energy[si0];
        const float egg_bio_before = sim.world_objects().biomass[sim.world_objects().resolve_dense(h_own_egg)];
        const float carc_bio_before = sim.world_objects().biomass[sim.world_objects().resolve_dense(h_carc)];
        sim.step_n(5);

        const uint32_t si1 = sim.entities().resolve_dense(h_sc);
        CC_CHECK(sim.entities().energy[si1] > e_before);
        // Own egg untouched; carcass actively consumed despite being farther than own egg!
        const uint32_t ed1 = sim.world_objects().resolve_dense(h_own_egg);
        const uint32_t cd1 = sim.world_objects().resolve_dense(h_carc);
        CC_CHECK(ed1 != cc::WorldObjectHandle::kInvalidSlot);
        CC_CHECK(cd1 != cc::WorldObjectHandle::kInvalidSlot);
        if (ed1 != cc::WorldObjectHandle::kInvalidSlot && cd1 != cc::WorldObjectHandle::kInvalidSlot) {
            CC_CHECK_NEAR(sim.world_objects().biomass[ed1], egg_bio_before, 1e-5f);
            CC_CHECK(sim.world_objects().biomass[cd1] < carc_bio_before - 0.01f);
        }

        // Now pick up the carcass with Grip, then invoke god-mode mutate_entity_by_id():
        // carrier must cleanly release the object without dangling CarryObject handles!
        sim.entities_mut().actuators[si1].ingest = 0.0f;
        sim.entities_mut().actuators[si1].carry = 1.0f;
        sim.step_n(2);
        const uint32_t si2 = sim.entities().resolve_dense(h_sc);
        CC_CHECK(sim.entities().latch_type[si2] == cc::LatchType::CarryObject);
        const cc::WorldObjectHandle carried_h = sim.entities().carried_object_handle[si2];
        CC_CHECK(carried_h.is_valid());
        CC_CHECK(sim.mutate_entity_by_id(sc_id, 1.0f, 123ULL));
        const uint32_t si3 = sim.entities().resolve_dense(h_sc);
        CC_CHECK(sim.entities().latch_type[si3] == cc::LatchType::None);
        CC_CHECK(!sim.entities().carried_object_handle[si3].is_valid());
        const uint32_t rel_d = sim.world_objects().resolve_dense(carried_h);
        CC_CHECK(rel_d != cc::WorldObjectHandle::kInvalidSlot);
        if (rel_d != cc::WorldObjectHandle::kInvalidSlot) {
            CC_CHECK((sim.world_objects().flags[rel_d] & cc::kWorldObjectFlagCarried) == 0U);
            CC_CHECK(!sim.world_objects().carrier_handle[rel_d].is_valid());
        }

        // Step until own egg hatches and verify thermodynamic embryonic HP maturation:
        // yolk-paid HP above 50% strictly deducts full cell_regen_energy_cost from egg energy!
        sim.entities_mut().actuators[si3].carry = 0.0f;
        const uint32_t prev_alive = sim.entities().count();
        for (int t = 0; t < 40 && sim.entities().count() == prev_alive; ++t) {
            sim.step();
        }
        CC_CHECK(sim.compute_stats().total_eggs_hatched == 1ULL);
        CC_CHECK(sim.entities().count() > prev_alive);
        const uint32_t hatch_idx = sim.entities().count() - 1U;
        const float core_max = cc::segment_max_hp(sim.entities().blueprint[hatch_idx].segments[0]);
        const float reserve_e = std::max(12.0f, sim.entities().max_energy[hatch_idx] * 0.50f);
        // Egg started with 12.0 ATP (<= reserve_e) -> must start at 50% Core HP with zero free HP!
        const float max_thermodynamic_hp =
            core_max * 0.50f + std::max(0.0f, 12.0f - reserve_e) / cfg.cell_regen_energy_cost + 0.5f;
        CC_CHECK(sim.entities().body[hatch_idx].segment_hp[0] <= max_thermodynamic_hp);
        CC_CHECK(sim.entities().energy[hatch_idx] >= 11.0f);

        // Pool-full saturation fallback conservation: fill remaining capacity, kill 4 creatures, verify conservation.
        const double m_sat0 = sim.compute_stats().total_matter;
        for (int k = 0; k < 4; ++k) {
            cc::EntitySpawnDesc victim{};
            victim.x = 120.0f + static_cast<float>(k) * 20.0f;
            victim.y = 120.0f;
            victim.z = sim.fields().sample_height(victim.x, victim.y) + 3.0f;
            victim.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            victim.use_blueprint = true;
            victim.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
            victim.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::QuadrupedGrazer));
            const auto hv = sim.spawn_entity(victim);
            CC_CHECK(hv.is_valid());
            const uint32_t vi = sim.entities().resolve_dense(hv);
            sim.entities_mut().energy[vi] = 0.0f;
            sim.entities_mut().body[vi].segment_hp[0] = 0.0f;
            sim.entities_mut().body[vi].total_hp = 0.0f;
            sim.entities_mut().hp[vi] = 0.0f;
        }
        const double m_sat_after_spawn = sim.compute_stats().total_matter;
        CC_CHECK(m_sat_after_spawn > m_sat0);
        sim.step_n(3);
        CC_CHECK(sim.world_objects().count() <= cfg.max_world_objects);
        CC_CHECK(std::abs(sim.compute_stats().total_matter - m_sat_after_spawn) < 1e-3);
    }
}

void test_milestone_c_query_circle_carry_rock_and_egg_parent_death() {
    // 1. WorldObjectPool::query_circle toroidal deduplication (even grid) & large-radius (11.5f) hit test.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 256.0f;
        cfg.world_height = 256.0f;
        cfg.grid_width = 16;   // even grid: cell = 16x16
        cfg.grid_height = 16;
        cfg.topology = cc::Topology::Toroidal;
        cfg.max_world_objects = 32;

        cc::WorldObjectPool wo;
        wo.init(cfg);

        // Place an object at the antipodal column (x = 136, y = 136) relative to query (8, 8).
        cc::WorldObjectDesc d0{};
        d0.kind = cc::ObjectKind::Carcass;
        d0.x = 136.0f;
        d0.y = 136.0f;
        d0.z = 10.0f;
        d0.radius = 2.0f;
        d0.biomass = 0.5f;
        CC_CHECK(wo.spawn(d0, nullptr).is_valid());

        // Place a large-radius (11.5f) object across a cell boundary where distance > search_r + 8.0f
        // but distance <= search_r + 11.5f (regression test for max_obj_r = kMaxWorldObjectRadius).
        cc::WorldObjectDesc d1{};
        d1.kind = cc::ObjectKind::Carcass;
        d1.x = 42.0f;
        d1.y = 8.0f;
        d1.z = 10.0f;
        d1.radius = 11.5f;
        d1.biomass = 1.0f;
        CC_CHECK(wo.spawn(d1, nullptr).is_valid());
        wo.rebuild_spatial_grid(cfg);

        // Full-world toroidal query must visit every object EXACTLY ONCE (zero duplicate callbacks).
        std::array<uint32_t, 2> hits = {0U, 0U};
        wo.query_circle(8.0f, 8.0f, 200.0f, cfg, [&](uint32_t idx, float, float, float) {
            if (idx < hits.size()) {
                ++hits[idx];
            }
        });
        CC_CHECK_EQ(hits[0], 1U);
        CC_CHECK_EQ(hits[1], 1U);

        // Query from cell 0 (x=15.0) with search_radius=24.0 against a radius=11.5 object in cell 3 (x=50.0):
        // distance = 35.0 <= 24.0 + 11.5 = 35.5; requires max_obj_r >= kMaxWorldObjectRadius (12.0) to scan cell 3.
        cc::WorldObjectDesc d2{};
        d2.kind = cc::ObjectKind::Carcass;
        d2.x = 50.0f; // cell 3 (48..64)
        d2.y = 8.0f;
        d2.z = 10.0f;
        d2.radius = 11.5f;
        d2.biomass = 1.0f;
        const cc::WorldObjectHandle h_d2 = wo.spawn(d2, nullptr);
        CC_CHECK(h_d2.is_valid());
        wo.rebuild_spatial_grid(cfg);
        const uint32_t idx_d2 = wo.resolve_dense(h_d2);
        uint32_t d2_hits = 0U;
        wo.query_circle(15.0f, 8.0f, 24.0f, cfg, [&](uint32_t idx, float, float, float) {
            if (idx == idx_d2) {
                ++d2_hits;
            }
        });
        CC_CHECK_EQ(d2_hits, 1U);

        // Non-finite / non-positive search radius safely returns zero hits without UB.
        uint32_t bad_hits = 0U;
        wo.query_circle(8.0f, 8.0f, std::numeric_limits<float>::infinity(), cfg, [&](uint32_t, float, float, float) {
            ++bad_hits;
        });
        wo.query_circle(8.0f, 8.0f, std::numeric_limits<float>::quiet_NaN(), cfg, [&](uint32_t, float, float, float) {
            ++bad_hits;
        });
        CC_CHECK_EQ(bad_hits, 0U);
    }

    // 2. Egg hatching on the exact tick its parent dies must NOT assign a stale dead family_parent handle.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 384.0f;
        cfg.world_height = 384.0f;
        cfg.grid_width = 24;
        cfg.grid_height = 24;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = cc::MapPreset::RiverDelta;
        cfg.seed = 20261231ULL;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 2;
        cfg.max_entities = 32;
        cfg.initial_entities = 0;
        cfg.abiogenesis_floor = 0;
        cfg.enable_micro_fauna = false;
        cfg.enable_world_objects = true;
        cfg.enable_social = true;
        cfg.max_world_objects = 32;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 40.0f;
        cfg.erosion_droplets = 0;
        cfg.egg_incubation_ticks = 10U;
        cfg.dt = 1.0f / 60.0f;

        cc::Simulation sim(cfg);
        (void)sim.apply_terrain_sculpt_brush(192.0f, 192.0f, 64.0f, -40.0f);

        cc::EntitySpawnDesc pdesc{};
        pdesc.x = 192.0f;
        pdesc.y = 192.0f;
        pdesc.z = sim.fields().sample_height(192.0f, 192.0f) + 3.0f;
        pdesc.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        pdesc.use_blueprint = true;
        pdesc.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        pdesc.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        pdesc.family_id = 77U;
        pdesc.group_id = 77U;
        const cc::EntityHandle h_parent = sim.spawn_entity(pdesc);
        CC_CHECK(h_parent.is_valid());
        const uint32_t pd = sim.entities().resolve_dense(h_parent);
        const cc::Genome pg = sim.extract_genome(pd);

        cc::WorldObjectDesc ed{};
        ed.kind = cc::ObjectKind::Egg;
        ed.x = 196.0f;
        ed.y = 192.0f;
        ed.z = sim.fields().sample_height(196.0f, 192.0f) + 2.0f;
        ed.radius = 1.8f;
        ed.biomass = 0.30f;
        ed.energy = 18.0f;
        ed.species_id = sim.entities().species_id[pd];
        ed.family_id = 77U;
        ed.group_id = 77U;
        ed.parent_id = sim.entities().id[pd];
        ed.parent_handle = h_parent;
        ed.max_age_ticks = 600U;
        const cc::WorldObjectHandle h_egg = sim.world_objects_mut().spawn(ed, &pg);
        CC_CHECK(h_egg.is_valid());
        const uint32_t od = sim.world_objects().resolve_dense(h_egg);
        // Set egg right on the verge of hatching AND set parent to die on this exact same tick.
        sim.world_objects_mut().incubation_progress[od] = 0.99f;
        sim.world_objects_mut().rebuild_spatial_grid(sim.config());
        sim.entities_mut().energy[pd] = 0.0f;
        sim.entities_mut().body[pd].segment_hp[0] = 0.0f;
        sim.entities_mut().body[pd].total_hp = 0.0f;
        sim.entities_mut().hp[pd] = 0.0f;

        sim.step();

        CC_CHECK(!sim.entities().is_alive(h_parent));
        CC_CHECK_EQ(sim.compute_stats().total_eggs_hatched, 1ULL);
        CC_CHECK_EQ(sim.entities().count(), 1U);
        if (sim.entities().count() == 1U) {
            CC_CHECK(!sim.entities().family_parent[0].is_valid());
            CC_CHECK(sim.entities().social_role[0] != cc::SocialRole::Juvenile);
        }
    }

    // 3. Ground carrier facing a rock wall must NOT push its carried WorldObject into the rock cell.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 256.0f;
        cfg.world_height = 256.0f;
        cfg.grid_width = 16; // cell = 16x16
        cfg.grid_height = 16;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = cc::MapPreset::RiverDelta;
        cfg.seed = 20261233ULL;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 2;
        cfg.max_entities = 16;
        cfg.initial_entities = 0;
        cfg.abiogenesis_floor = 0;
        cfg.enable_micro_fauna = false;
        cfg.enable_world_objects = true;
        cfg.max_world_objects = 16;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 80.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 0.90f;
        cfg.dt = 1.0f / 60.0f;

        cc::Simulation sim(cfg);
        (void)sim.apply_terrain_sculpt_brush(128.0f, 136.0f, 80.0f, -80.0f);
        // Sculpt a rock wall centered on cell (8, 8) (center 136, 136 -> world x in [128, 144)).
        (void)sim.apply_rock_brush(136.0f, 136.0f, 16.0f, true);
        CC_CHECK(sim.fields().is_rock_at(136.0f, 136.0f));
        CC_CHECK(!sim.fields().is_rock_at(124.0f, 136.0f));

        cc::EntitySpawnDesc desc{};
        desc.x = 114.0f;
        desc.y = 136.0f;
        desc.z = sim.fields().sample_height(114.0f, 136.0f) + 3.0f;
        desc.yaw = 0.0f; // facing +X toward the rock cell at x=128..144
        desc.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        desc.use_blueprint = true;
        desc.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        desc.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        desc.initial_energy_ratio = 0.95f;
        const cc::EntityHandle hc = sim.spawn_entity(desc);
        CC_CHECK(hc.is_valid());

        cc::WorldObjectDesc cd{};
        cd.kind = cc::ObjectKind::Carcass;
        cd.x = 118.0f;
        cd.y = 136.0f;
        cd.z = sim.fields().sample_height(118.0f, 136.0f) + 2.0f;
        cd.radius = 2.0f;
        cd.biomass = 0.50f;
        cd.energy = 30.0f;
        cd.max_age_ticks = 3600U;
        const cc::WorldObjectHandle ho = sim.world_objects_mut().spawn(cd, nullptr);
        CC_CHECK(ho.is_valid());
        sim.world_objects_mut().rebuild_spatial_grid(sim.config());

        const uint32_t di = sim.entities().resolve_dense(hc);
        sim.entities_mut().actuators[di].carry = 1.0f;
        sim.step_n(2);
        const uint32_t di1 = sim.entities().resolve_dense(hc);
        CC_CHECK(sim.entities().latch_type[di1] == cc::LatchType::CarryObject);

        // Move carrier right up to the rock wall edge (open cell 7, x=125) facing +X so its Grip tip
        // projects across x=128 into rock cell (8, 8); carried object must NOT embed into rock.
        sim.entities_mut().x[di1] = 125.0f;
        sim.entities_mut().y[di1] = 136.0f;
        sim.entities_mut().yaw[di1] = 0.0f;
        sim.step();

        const uint32_t di2 = sim.entities().resolve_dense(hc);
        const uint32_t oi2 = sim.world_objects().resolve_dense(ho);
        CC_CHECK(sim.entities().latch_type[di2] == cc::LatchType::CarryObject);
        CC_CHECK(oi2 != cc::WorldObjectHandle::kInvalidSlot);
        if (oi2 != cc::WorldObjectHandle::kInvalidSlot) {
            CC_CHECK(!sim.fields().is_rock_at(sim.world_objects().x[oi2], sim.world_objects().y[oi2]));
        }
    }
}

void test_milestone_d_courtship_social_learning_and_cleaner_symbiosis() {
    auto make_arena = [](uint64_t seed, cc::DeterminismMode mode) {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Toroidal;
        cfg.map_preset = cc::MapPreset::Archipelago;
        cfg.seed = seed;
        cfg.determinism_mode = mode;
        cfg.num_threads = 4;
        cfg.max_entities = 256;
        cfg.initial_entities = 0;
        cfg.abiogenesis_floor = 0;
        cfg.enable_micro_fauna = false;
        cfg.enable_world_objects = true;
        cfg.enable_social = true;
        cfg.social_radius = 120.0f;
        cfg.social_update_interval_ticks = 600;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 8.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.02f;
        cfg.repro_min_age_ticks = 0;
        cfg.repro_cooldown_ticks = 60;
        cfg.sexual_energy_cost_scale = 0.50f;
        cfg.dt = 1.0f / 60.0f;
        return cfg;
    };

    for (cc::DeterminismMode mode : {cc::DeterminismMode::StrictBitwise, cc::DeterminismMode::FastParallel}) {
        // 1. Active Mate Choice & Fisherian Selectivity Bias (Ornament & Song)
        {
            // 1A: Ornament-selective female rejects unadorned non-displaying male, accepts flaring Crest male.
            auto cfg = make_arena(88001ULL + static_cast<uint64_t>(mode), mode);
            cc::Simulation sim(cfg);

            cc::Genome g_base = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::SkyGlider));
            g_base.traits.oviparity = 0.10f; // Live birth for immediate sexual birth check
            g_base.traits.repro_energy_ratio = 0.50f;
            g_base.traits.pattern_contrast = 0.10f;

            // Plain blueprint without Crest (still genetically close enough to mate!)
            cc::BodyBlueprint plain_bp{};
            plain_bp.bilateral_symmetry = false;
            plain_bp.count = 1;
            plain_bp.segments[0] = g_base.blueprint.segments[0];
            plain_bp = cc::sanitize_blueprint(plain_bp);

            cc::BodyBlueprint ornate_bp = plain_bp;
            ornate_bp.count = 2;
            ornate_bp.segments[1].parent_idx = 0;
            ornate_bp.segments[1].type = cc::OrganType::Crest;
            ornate_bp.segments[1].attach_u = 0.8f;
            ornate_bp.segments[1].attach_pitch = 0.8f;
            ornate_bp.segments[1].length = 3.0f;
            ornate_bp.segments[1].radius_x = 1.4f;
            ornate_bp.segments[1].radius_y = 0.4f;
            ornate_bp = cc::sanitize_blueprint(ornate_bp);

            // Ensure mating distance allows mating based purely on courtship selectivity
            auto spawn_bird = [&](float x, cc::BiologicalSex sx, const cc::BodyBlueprint& bp, bool choosy) {
                cc::EntitySpawnDesc d{};
                d.x = x;
                d.y = 250.0f;
                d.z = sim.fields().sample_height(x, 250.0f) + 5.0f;
                d.species_id = 11U;
                d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
                d.use_blueprint = true;
                d.blueprint = bp;
                d.use_brain = true;
                d.brain = g_base.brain;
                d.traits = g_base.traits;
                if (choosy) {
                    d.traits.mate_pref_ornament = 0.92f;
                    d.traits.mate_pref_song = 0.04f;
                    d.traits.mate_pref_dominance = 0.04f;
                    d.traits.mate_selectivity = 0.60f;
                } else {
                    d.traits.mate_selectivity = 0.05f;
                }
                d.sex = sx;
                d.initial_energy_ratio = 0.95f;
                const auto h = sim.spawn_entity(d);
                CC_CHECK(h.is_valid());
                sim.entities_mut().actuators[sim.entities().resolve_dense(h)].want_reproduce_sexual = true;
                return h;
            };

            const auto h_fem = spawn_bird(250.0f, cc::BiologicalSex::Female, plain_bp, true);
            const auto h_plain = spawn_bird(253.0f, cc::BiologicalSex::Male, plain_bp, false);
            sim.step_n(3);
            CC_CHECK_EQ(sim.compute_stats().total_sexual_births, 0ULL);
            CC_CHECK_EQ(sim.compute_stats().total_courtship_matings, 0ULL);

            // Despawn plain male; spawn crested displaying male -> accepted!
            sim.entities_mut().despawn(h_plain);
            const auto h_ornate = spawn_bird(253.0f, cc::BiologicalSex::Male, ornate_bp, false);
            const uint32_t io = sim.entities().resolve_dense(h_ornate);
            sim.entities_mut().actuators[io].display = 1.0f;
            sim.entities_mut().actuators[io].color_glow = 1.0f;
            sim.entities_mut().actuators[io].court = 1.0f;
            // Re-align female position to ensure immediate overlap
            const uint32_t ifem = sim.entities().resolve_dense(h_fem);
            sim.entities_mut().x[ifem] = 250.0f;
            sim.entities_mut().y[ifem] = 250.0f;
            sim.entities_mut().z[ifem] = sim.entities().z[io];

            sim.step_n(2);
            const auto st_orn = sim.compute_stats();
            CC_CHECK(st_orn.total_sexual_births >= 1ULL);
            CC_CHECK(st_orn.total_courtship_matings >= 1ULL);
            const uint32_t io2 = sim.entities().resolve_dense(h_ornate);
            CC_CHECK(io2 != cc::EntityHandle::kInvalidSlot);
            if (io2 != cc::EntityHandle::kInvalidSlot) {
                const float disp_peak = sim.entities().courtship_display_score[io2];
                CC_CHECK(disp_peak > 0.50f);

                // Stop displaying: courtship_display_score must decay smoothly toward 0 (no passive floor!)
                sim.entities_mut().actuators[io2].display = 0.0f;
                sim.entities_mut().actuators[io2].color_glow = 0.0f;
                sim.entities_mut().actuators[io2].court = 0.0f;
                sim.step_n(240); // 4 seconds at exp(-0.30 * dt) -> drops below 0.30 * disp_peak
                const uint32_t io3 = sim.entities().resolve_dense(h_ornate);
                CC_CHECK(io3 != cc::EntityHandle::kInvalidSlot);
                if (io3 != cc::EntityHandle::kInvalidSlot) {
                    CC_CHECK(sim.entities().courtship_display_score[io3] < disp_peak * 0.35f);
                }
            }
        }

        // 1A-Cross: Channel isolation — ornament-selective female MUST reject plain VocalSac singer (song != ornament),
        // and song-selective female MUST reject silent crested displaying male (ornament != song).
        {
            auto cfg = make_arena(88005ULL + static_cast<uint64_t>(mode), mode);
            cc::Simulation sim(cfg);

            cc::Genome g_base = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::SaltatorialHopper));
            g_base.traits.oviparity = 0.10f;
            g_base.traits.repro_energy_ratio = 0.50f;
            g_base.traits.pattern_type = 0U;
            g_base.traits.pattern_contrast = 0.05f;

            // Plain VocalSac blueprint (has VocalSac, NO Crest)
            cc::BodyBlueprint singer_bp{};
            singer_bp.bilateral_symmetry = false;
            singer_bp.count = 2;
            singer_bp.segments[0] = g_base.blueprint.segments[0];
            singer_bp.segments[1].parent_idx = 0;
            singer_bp.segments[1].type = cc::OrganType::VocalSac;
            singer_bp.segments[1].param = 1U; // Courtship song
            singer_bp.segments[1].attach_u = 0.6f;
            singer_bp.segments[1].length = 1.8f;
            singer_bp.segments[1].radius_x = 0.8f;
            singer_bp.segments[1].radius_y = 0.8f;
            singer_bp = cc::sanitize_blueprint(singer_bp);

            cc::EntitySpawnDesc df{};
            df.x = 250.0f;
            df.y = 250.0f;
            df.z = sim.fields().sample_height(250.0f, 250.0f) + 5.0f;
            df.species_id = 13U;
            df.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            df.use_blueprint = true;
            df.blueprint = singer_bp;
            df.use_brain = true;
            df.brain = g_base.brain;
            df.traits = g_base.traits;
            df.traits.mate_pref_ornament = 0.96f;
            df.traits.mate_pref_song = 0.02f;
            df.traits.mate_pref_dominance = 0.02f;
            df.traits.mate_selectivity = 0.60f;
            df.sex = cc::BiologicalSex::Female;
            df.initial_energy_ratio = 0.95f;
            const auto h_orn_fem = sim.spawn_entity(df);

            cc::EntitySpawnDesc dm = df;
            dm.x = 253.0f;
            dm.traits.mate_selectivity = 0.05f;
            dm.sex = cc::BiologicalSex::Male;
            const auto h_plain_singer = sim.spawn_entity(dm);

            const uint32_t if0 = sim.entities().resolve_dense(h_orn_fem);
            const uint32_t im0 = sim.entities().resolve_dense(h_plain_singer);
            sim.entities_mut().actuators[if0].want_reproduce_sexual = true;
            sim.entities_mut().actuators[im0].want_reproduce_sexual = true;
            sim.entities_mut().actuators[im0].vocal = 1.0f; // Sings via VocalSac (param=1), display=0, court=0, glow=0

            sim.step();
            const uint32_t im1 = sim.entities().resolve_dense(h_plain_singer);
            CC_CHECK(sim.entities().courtship_song_score[im1] > 0.85f);
            CC_CHECK(sim.entities().courtship_display_score[im1] < 0.05f); // Song must NOT pollute visual display score!

            // Keep overlapping while song_score is high -> ornament-selective female must STILL reject!
            const uint32_t if1 = sim.entities().resolve_dense(h_orn_fem);
            sim.entities_mut().actuators[im1].vocal = 0.0f;
            sim.entities_mut().x[im1] = sim.entities().x[if1] + 2.0f;
            sim.entities_mut().y[im1] = sim.entities().y[if1];
            sim.entities_mut().z[im1] = sim.entities().z[if1];
            sim.step_n(2);
            CC_CHECK_EQ(sim.compute_stats().total_sexual_births, 0ULL);

            // Also verify song-selective female REJECTS silent crested flaring male (ornament != song).
            cc::BodyBlueprint crest_bp = singer_bp;
            crest_bp.segments[1].type = cc::OrganType::Crest;
            crest_bp = cc::sanitize_blueprint(crest_bp);
            cc::EntitySpawnDesc df_song = df;
            df_song.species_id = 14U;
            df_song.x = 300.0f;
            df_song.y = 300.0f;
            df_song.z = sim.fields().sample_height(300.0f, 300.0f) + 5.0f;
            df_song.blueprint = crest_bp;
            df_song.traits.mate_pref_ornament = 0.02f;
            df_song.traits.mate_pref_song = 0.96f;
            df_song.traits.mate_pref_dominance = 0.02f;
            df_song.traits.mate_selectivity = 0.65f;
            const auto h_song_fem = sim.spawn_entity(df_song);
            cc::EntitySpawnDesc dm_crest = df_song;
            dm_crest.x = 302.5f;
            dm_crest.traits.mate_selectivity = 0.05f;
            dm_crest.sex = cc::BiologicalSex::Male;
            const auto h_silent_crest = sim.spawn_entity(dm_crest);
            const uint32_t isf = sim.entities().resolve_dense(h_song_fem);
            const uint32_t isc = sim.entities().resolve_dense(h_silent_crest);
            sim.entities_mut().actuators[isf].want_reproduce_sexual = true;
            sim.entities_mut().actuators[isc].want_reproduce_sexual = true;
            sim.entities_mut().actuators[isc].display = 1.0f;
            sim.entities_mut().actuators[isc].color_glow = 1.0f;
            sim.entities_mut().actuators[isc].court = 1.0f;
            sim.step_n(2);
            CC_CHECK(sim.entities().courtship_display_score[sim.entities().resolve_dense(h_silent_crest)] > 0.60f);
            CC_CHECK(sim.entities().courtship_song_score[sim.entities().resolve_dense(h_silent_crest)] < 0.05f);
            CC_CHECK_EQ(sim.compute_stats().total_sexual_births, 0ULL);

            // Also verify high alarm suppresses O_COURT-initiated VocalSac courtship singing.
            sim.entities_mut().vocal_cooldown[sim.entities().resolve_dense(h_plain_singer)] = 0U;
            sim.entities_mut().courtship_song_score[sim.entities().resolve_dense(h_plain_singer)] = 0.0f;
            sim.entities_mut().alarm_level[sim.entities().resolve_dense(h_plain_singer)] = 0.90f;
            sim.entities_mut().actuators[sim.entities().resolve_dense(h_plain_singer)].vocal = 0.0f;
            sim.entities_mut().actuators[sim.entities().resolve_dense(h_plain_singer)].court = 0.95f;
            sim.step();
            CC_CHECK(sim.entities().courtship_song_score[sim.entities().resolve_dense(h_plain_singer)] < 0.05f);
        }

        // 1B: Song-selective female rejects silent male, accepts VocalSac courtship singer + score decays smoothly.
        {
            auto cfg = make_arena(88010ULL + static_cast<uint64_t>(mode), mode);
            cc::Simulation sim(cfg);

            cc::Genome g_hop = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::SaltatorialHopper));
            g_hop.traits.oviparity = 0.10f;
            g_hop.traits.repro_energy_ratio = 0.50f;

            cc::EntitySpawnDesc df{};
            df.x = 250.0f;
            df.y = 250.0f;
            df.z = sim.fields().sample_height(250.0f, 250.0f) + 5.0f;
            df.species_id = 12U;
            df.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            df.use_blueprint = true;
            df.blueprint = g_hop.blueprint;
            df.use_brain = true;
            df.brain = g_hop.brain;
            df.traits = g_hop.traits;
            df.traits.mate_pref_ornament = 0.02f;
            df.traits.mate_pref_song = 0.96f;
            df.traits.mate_pref_dominance = 0.02f;
            df.traits.mate_selectivity = 0.65f;
            df.sex = cc::BiologicalSex::Female;
            df.initial_energy_ratio = 0.95f;
            const auto h_fem = sim.spawn_entity(df);

            cc::EntitySpawnDesc dm = df;
            dm.x = 253.0f;
            dm.traits.mate_selectivity = 0.05f;
            dm.sex = cc::BiologicalSex::Male;
            const auto h_mal = sim.spawn_entity(dm);

            auto& pool = sim.entities_mut();
            pool.actuators[pool.resolve_dense(h_fem)].want_reproduce_sexual = true;
            pool.actuators[pool.resolve_dense(h_mal)].want_reproduce_sexual = true;

            // Silent male -> rejected!
            sim.step_n(2);
            CC_CHECK_EQ(sim.compute_stats().total_sexual_births, 0ULL);

            // Now male sings a courtship call via VocalSac!
            const uint32_t im = sim.entities().resolve_dense(h_mal);
            const uint32_t ifem = sim.entities().resolve_dense(h_fem);
            sim.entities_mut().x[ifem] = 250.0f;
            sim.entities_mut().y[ifem] = 250.0f;
            sim.entities_mut().x[im] = 253.0f;
            sim.entities_mut().y[im] = 250.0f;
            sim.entities_mut().z[im] = sim.entities().z[ifem];
            sim.entities_mut().actuators[im].vocal = 1.0f;
            sim.entities_mut().actuators[im].court = 1.0f;

            // Tick 1: VocalSac fires in commit_world_effects_and_triggers -> song score spikes to 1.0!
            sim.step();
            const uint32_t im1 = sim.entities().resolve_dense(h_mal);
            const float song_peak = sim.entities().courtship_song_score[im1];
            CC_CHECK(song_peak > 0.85f);
            CC_CHECK(sim.compute_stats().active_acoustic_events >= 1U);
            CC_CHECK(sim.compute_stats().active_world_effects >= 1U);

            // Stop singing, keep touching -> song score decays smoothly and mate accepts on next tick!
            sim.entities_mut().actuators[im1].vocal = 0.0f;
            sim.entities_mut().actuators[im1].court = 0.0f;
            const uint32_t ifem1 = sim.entities().resolve_dense(h_fem);
            sim.entities_mut().x[im1] = sim.entities().x[ifem1] + 2.0f;
            sim.entities_mut().y[im1] = sim.entities().y[ifem1];
            sim.entities_mut().z[im1] = sim.entities().z[ifem1];
            sim.step();

            const uint32_t im2 = sim.entities().resolve_dense(h_mal);
            CC_CHECK(sim.entities().courtship_song_score[im2] < song_peak);
            CC_CHECK(sim.entities().courtship_song_score[im2] > 0.50f);
            CC_CHECK(sim.compute_stats().total_sexual_births >= 1ULL);
            CC_CHECK(sim.compute_stats().total_courtship_matings >= 1ULL);
        }

        // 2. Juvenile Social Learning (Cultural Transmission from Parent & Pack Alpha)
        {
            auto cfg = make_arena(88020ULL + static_cast<uint64_t>(mode), mode);
            cfg.social_radius = 100.0f; // 0.4 * social_radius = 40.0
            cfg.juvenile_bond_max_age_ticks = 600;
            cc::Simulation sim(cfg);

            cc::Genome g = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::AquaticHunter));
            // Find one plastic synapse and one non-plastic synapse in the hunter brain.
            uint32_t plastic_idx = cc::kMaxBrainSynapses;
            uint32_t fixed_idx = cc::kMaxBrainSynapses;
            for (uint32_t s = 0; s < g.brain.synapse_count; ++s) {
                const auto& sy = g.brain.synapses[s];
                if (cc::synapse_enabled(sy) && sy.plastic_q != 0 && plastic_idx == cc::kMaxBrainSynapses) {
                    plastic_idx = s;
                }
                if (cc::synapse_enabled(sy) && sy.plastic_q == 0 && fixed_idx == cc::kMaxBrainSynapses) {
                    fixed_idx = s;
                }
            }
            CC_CHECK(plastic_idx < g.brain.synapse_count);
            CC_CHECK(fixed_idx < g.brain.synapse_count);

            cc::EntitySpawnDesc dp{};
            dp.x = 200.0f;
            dp.y = 200.0f;
            dp.z = sim.fields().sample_height(200.0f, 200.0f) + 5.0f;
            dp.species_id = 21U;
            dp.group_id = 77U;
            dp.family_id = 500U;
            dp.social_role = cc::SocialRole::Alpha;
            dp.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            dp.use_blueprint = true;
            dp.blueprint = g.blueprint;
            dp.use_brain = true;
            dp.brain = g.brain;
            dp.traits = g.traits;
            dp.initial_energy_ratio = 0.85f;
            const auto h_parent = sim.spawn_entity(dp);

            // Imprint a strong learned weight shift (-2.0 from base) onto the parent's plastic synapse!
            const uint32_t ip0 = sim.entities().resolve_dense(h_parent);
            const float base_w = cc::brain_decode_weight(sim.entities().brain[ip0].synapses[plastic_idx].weight_q);
            const float target_learned_w = std::clamp(base_w - 2.0f, -cc::kBrainLiveWeightMax, cc::kBrainLiveWeightMax);
            const float fixed_base_w = cc::brain_decode_weight(sim.entities().brain[ip0].synapses[fixed_idx].weight_q);
            sim.entities_mut().brain_state[ip0].set_live_weight(plastic_idx, target_learned_w);

            auto spawn_juv = [&](float x, cc::EntityHandle par_h, cc::EntityHandle alpha_h) {
                cc::EntitySpawnDesc dj = dp;
                dj.x = x;
                dj.social_role = cc::SocialRole::Juvenile;
                dj.family_parent = par_h;
                dj.initial_grown_segments = 1U;
                const auto h = sim.spawn_entity(dj);
                CC_CHECK(h.is_valid());
                const uint32_t idx = sim.entities().resolve_dense(h);
                sim.entities_mut().group_alpha[idx] = alpha_h;
                return h;
            };

            // Near bonded juvenile (dist = 18 <= 40), far bonded juvenile (dist = 75 > 40),
            // and orphan juvenile learning from pack Alpha (dist = 20 <= 40, no living family_parent).
            const auto h_near = spawn_juv(218.0f, h_parent, h_parent);
            const auto h_far = spawn_juv(275.0f, h_parent, h_parent);
            const auto h_alpha_juv = spawn_juv(180.0f, cc::kInvalidHandle, h_parent);

            const float w_near_init = sim.entities().brain_state[sim.entities().resolve_dense(h_near)].live_weight(plastic_idx);
            const float init_gap = std::abs(w_near_init - target_learned_w);
            CC_CHECK(init_gap > 1.5f);

            sim.step_n(45);

            const uint32_t i_near = sim.entities().resolve_dense(h_near);
            const uint32_t i_far = sim.entities().resolve_dense(h_far);
            const uint32_t i_ajuv = sim.entities().resolve_dense(h_alpha_juv);
            const float w_near_after = sim.entities().brain_state[i_near].live_weight(plastic_idx);
            const float w_far_after = sim.entities().brain_state[i_far].live_weight(plastic_idx);
            const float w_ajuv_after = sim.entities().brain_state[i_ajuv].live_weight(plastic_idx);
            const float w_near_fixed = sim.entities().brain_state[i_near].live_weight(fixed_idx);

            // Near juvenile & alpha-mentored juvenile clearly converged toward mentor's learned delta!
            CC_CHECK(std::abs(w_near_after - target_learned_w) < init_gap * 0.55f);
            CC_CHECK(std::abs(w_ajuv_after - target_learned_w) < init_gap * 0.55f);
            // Far juvenile outside 0.4 * social_radius did NOT assimilate!
            CC_CHECK_NEAR(w_far_after, w_near_init, 0.02f);
            // Non-plastic synapse remained completely untouched!
            CC_CHECK_NEAR(w_near_fixed, fixed_base_w, 1e-3f);
            const auto st_cult = sim.compute_stats();
            CC_CHECK(st_cult.total_cultural_imitations >= 20ULL);
            CC_CHECK(st_cult.mean_brain_plasticity_delta > 0.01);
        }

        // 3. Cross-Species Cleaner Symbiosis / Mutualism + Negative Guards + Exact Matter Conservation
        {
            auto cfg = make_arena(88030ULL + static_cast<uint64_t>(mode), mode);
            cfg.toxin_decay_rate = 0.01f; // Slow natural detox so cleaner effect stands out sharply
            cfg.toxin_hp_damage_rate = 0.0f; // Isolate combat HP checks from ambient toxin tick damage
            cc::Simulation sim(cfg);

            // Large toxin-loaded host (Species 50, aggressive RaptorialPredator with Mouth ingest = 1.0!)
            cc::Genome g_host = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::RaptorialPredator));
            cc::EntitySpawnDesc dh{};
            dh.x = 250.0f;
            dh.y = 250.0f;
            dh.z = sim.fields().sample_height(250.0f, 250.0f) + 5.0f;
            dh.species_id = 50U;
            dh.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            dh.use_blueprint = true;
            dh.blueprint = g_host.blueprint;
            dh.use_brain = true;
            dh.brain = g_host.brain;
            dh.traits = g_host.traits;
            dh.initial_energy_ratio = 0.85f;
            const auto h_host = sim.spawn_entity(dh);

            // Small low-aggression cleaner of a DIFFERENT species (Species 60, HoverInsect)
            cc::Genome g_clean = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::HoverInsect));
            cc::EntitySpawnDesc dc{};
            dc.x = 253.0f;
            dc.y = 250.0f;
            dc.z = dh.z;
            dc.species_id = 60U;
            dc.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            dc.use_blueprint = true;
            dc.blueprint = g_clean.blueprint;
            dc.use_brain = true;
            dc.brain = g_clean.brain;
            dc.traits = g_clean.traits;
            dc.traits.diet = 0.15f;
            dc.initial_energy_ratio = 0.50f;
            const auto h_clean = sim.spawn_entity(dc);

            const uint32_t ih0 = sim.entities().resolve_dense(h_host);
            const uint32_t ic0 = sim.entities().resolve_dense(h_clean);
            CC_CHECK(sim.entities().mass[ic0] < sim.entities().mass[ih0] * 0.85f);
            CC_CHECK(sim.entities().species_id[ic0] != sim.entities().species_id[ih0]);

            sim.entities_mut().toxin_load[ih0] = 10.0f;
            sim.entities_mut().actuators[ih0].ingest = 1.0f; // Host would normally bite on contact!
            sim.entities_mut().actuators[ic0].share_care = 0.90f;
            sim.entities_mut().actuators[ic0].dominance_act = 0.0f;
            sim.entities_mut().actuators[ic0].venom = 0.0f;
            sim.entities_mut().actuators[ic0].limb_action = 0.0f;

            const double matter_before = sim.compute_stats().total_matter;
            const float host_hp_before = sim.entities().hp[ih0];
            const float clean_hp_before = sim.entities().hp[ic0];
            const float clean_e_before = sim.entities().energy[ic0];

            for (int t = 0; t < 15; ++t) {
                const uint32_t ih = sim.entities().resolve_dense(h_host);
                const uint32_t ic = sim.entities().resolve_dense(h_clean);
                sim.entities_mut().x[ic] = sim.entities().x[ih] + 2.0f;
                sim.entities_mut().y[ic] = sim.entities().y[ih];
                sim.entities_mut().z[ic] = sim.entities().z[ih];
                sim.step();
            }

            const auto st_sym = sim.compute_stats();
            const uint32_t ih1 = sim.entities().resolve_dense(h_host);
            const uint32_t ic1 = sim.entities().resolve_dense(h_clean);
            CC_CHECK(st_sym.total_symbiotic_cleanings >= 10ULL);
            CC_CHECK(sim.entities().toxin_load[ih1] < 8.8f);
            CC_CHECK(sim.entities().energy[ic1] > clean_e_before);
            // Zero combat harm & zero host retaliation!
            CC_CHECK_NEAR(sim.entities().hp[ih1], host_hp_before, 1e-4f);
            CC_CHECK_NEAR(sim.entities().hp[ic1], clean_hp_before, 1e-4f);
            CC_CHECK(sim.entities().alarm_level[ih1] < 0.05f);
            CC_CHECK(!sim.entities().pack_target[ih1].is_valid());
            // Exact closed-system matter conservation!
            CC_CHECK(std::abs(st_sym.total_matter - matter_before) < 1e-4);

            // Negative edge cases: turning off share_care OR firing shock/launch must NOT increment cleanings.
            const uint64_t cleanings_before_neg = st_sym.total_symbiotic_cleanings;
            sim.entities_mut().actuators[ic1].share_care = 0.10f;
            sim.entities_mut().x[ic1] = sim.entities().x[ih1] + 2.0f;
            sim.entities_mut().y[ic1] = sim.entities().y[ih1];
            sim.entities_mut().z[ic1] = sim.entities().z[ih1];
            sim.step();
            CC_CHECK_EQ(sim.compute_stats().total_symbiotic_cleanings, cleanings_before_neg);

            const uint32_t ih2 = sim.entities().resolve_dense(h_host);
            const uint32_t ic2 = sim.entities().resolve_dense(h_clean);
            if (ih2 != cc::EntityHandle::kInvalidSlot && ic2 != cc::EntityHandle::kInvalidSlot) {
                sim.entities_mut().toxin_load[ih2] = 8.0f;
                sim.entities_mut().actuators[ic2].share_care = 0.90f;
                sim.entities_mut().actuators[ic2].shock = 0.90f;
                sim.entities_mut().x[ic2] = sim.entities().x[ih2] + 2.0f;
                sim.entities_mut().y[ic2] = sim.entities().y[ih2];
                sim.entities_mut().z[ic2] = sim.entities().z[ih2];
                sim.step();
                CC_CHECK_EQ(sim.compute_stats().total_symbiotic_cleanings, cleanings_before_neg);
            }
        }
    }
}

void test_god_mode_inspection_and_live_climate_api() {
    // 1. kill_entity_by_id, mutate_entity_by_id, find_species_member, spawn_archetype_at,
    //    spawn_genome_at, rock rejection, and apply_live_climate.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 31415ULL;
        cfg.num_threads = 2;
        cfg.max_entities = 256;
        cfg.initial_entities = 0;
        cfg.abiogenesis_floor = 0;
        cfg.enable_micro_fauna = false;
        cfg.sea_level = 0.35f;
        cfg.terrain_height_scale = 40.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 0.90f;
        cfg.dt = 1.0f / 60.0f;

        cc::Simulation sim(cfg);

        // Flatten an open patch and sculpt a rock patch for rock-rejection checks.
        (void)sim.apply_terrain_sculpt_brush(256.0f, 256.0f, 160.0f, -40.0f);
        (void)sim.apply_rock_brush(80.0f, 80.0f, 24.0f, true);
        CC_CHECK(sim.fields().is_rock_at(80.0f, 80.0f));
        CC_CHECK(!sim.fields().is_rock_at(256.0f, 256.0f));

        // Missing IDs must return false cleanly without mutating state.
        const uint64_t h_empty = sim.compute_state_hash();
        CC_CHECK(!sim.kill_entity_by_id(0ULL));
        CC_CHECK(!sim.kill_entity_by_id(999999ULL));
        CC_CHECK(!sim.mutate_entity_by_id(0ULL, 1.0f, 1ULL));
        CC_CHECK(!sim.mutate_entity_by_id(999999ULL, 1.0f, 1ULL));
        CC_CHECK_EQ(sim.find_species_member(42U), cc::EntityHandle::kInvalidSlot);
        CC_CHECK_EQ(sim.compute_state_hash(), h_empty);

        // Spawn all 14 archetypes on open ground + verify rock & NaN rejections.
        const float nan = std::numeric_limits<float>::quiet_NaN();
        CC_CHECK(!sim.spawn_archetype_at(0U, 80.0f, 80.0f, 1ULL).is_valid());
        CC_CHECK(!sim.spawn_archetype_at(0U, nan, 256.0f, 1ULL).is_valid());
        for (uint32_t a = 0; a < cc::kArchetypeCount; ++a) {
            const float sx = 180.0f + static_cast<float>(a % 7U) * 18.0f;
            const float sy = 200.0f + static_cast<float>(a / 7U) * 24.0f;
            const cc::EntityHandle h = sim.spawn_archetype_at(a, sx, sy, 100ULL + a);
            CC_CHECK(h.is_valid());
            const uint32_t idx = sim.entities().resolve_dense(h);
            CC_CHECK(idx != cc::EntityHandle::kInvalidSlot);
            CC_CHECK_EQ(sim.entities().species_id[idx], a + 1U);
            CC_CHECK(std::isfinite(sim.entities().x[idx]) && std::isfinite(sim.entities().z[idx]));
        }
        CC_CHECK_EQ(sim.entities().count(), cc::kArchetypeCount);

        // spawn_genome_at with custom preferred_species_id & generation + rock rejection.
        const cc::Genome custom_g = cc::make_archetype_genome(0U);
        CC_CHECK(!sim.spawn_genome_at(custom_g, 80.0f, 80.0f, 777U, 12U).is_valid());
        const cc::EntityHandle hg1 = sim.spawn_genome_at(custom_g, 300.0f, 300.0f, 777U, 12U);
        const cc::EntityHandle hg2 = sim.spawn_genome_at(custom_g, 315.0f, 300.0f, 777U, 12U);
        CC_CHECK(hg1.is_valid() && hg2.is_valid());
        const uint32_t ig1 = sim.entities().resolve_dense(hg1);
        const uint32_t ig2 = sim.entities().resolve_dense(hg2);
        CC_CHECK_EQ(sim.entities().species_id[ig1], 777U);
        CC_CHECK_EQ(sim.entities().generation[ig1], 12U);
        CC_CHECK(sim.phylogeny().find_species(777U) != nullptr);

        // find_species_member picks highest-energy member and returns kInvalidSlot after extinction.
        sim.entities_mut().energy[ig1] = 2.0f;
        sim.entities_mut().energy[ig2] = 9.5f;
        CC_CHECK_EQ(sim.find_species_member(777U), ig2);

        // mutate_entity_by_id mutates alive entity and increments total_mutations.
        const uint64_t id_g1 = sim.entities().id[ig1];
        const uint64_t muts_before = sim.compute_stats().total_mutations;
        CC_CHECK(sim.mutate_entity_by_id(id_g1, 2.0f, 55ULL));
        CC_CHECK(sim.compute_stats().total_mutations > muts_before);

        // kill_entity_by_id removes entity, increments total_deaths, and strictly conserves matter!
        const double matter_before_kill = sim.compute_stats().total_matter;
        const uint64_t deaths_before = sim.compute_stats().total_deaths;
        const uint64_t id_g2 = sim.entities().id[sim.entities().resolve_dense(hg2)];
        CC_CHECK(sim.kill_entity_by_id(id_g1));
        CC_CHECK(!sim.kill_entity_by_id(id_g1)); // Second kill on dead ID returns false
        CC_CHECK(sim.kill_entity_by_id(id_g2));
        CC_CHECK_EQ(sim.compute_stats().total_deaths, deaths_before + 2ULL);
        CC_CHECK_NEAR(sim.compute_stats().total_matter, matter_before_kill, 1e-4);
        CC_CHECK_EQ(sim.find_species_member(777U), cc::EntityHandle::kInvalidSlot);

        // apply_live_climate toggles & weather modes (including NaN & clamping safety).
        cc::LiveClimateUpdate upd{};
        upd.has_enable_ecology = true;
        upd.enable_ecology = false;
        upd.has_enable_reproduction = true;
        upd.enable_reproduction = false;
        upd.has_enable_social = true;
        upd.enable_social = false;
        upd.has_enable_weather = true;
        upd.enable_weather = false;
        upd.has_weather_mode = true;
        upd.weather_mode = cc::WeatherMode::PinnedThunderstorm;
        upd.has_weather_intensity = true;
        upd.weather_intensity = 9.0f; // clamped to 3.0f
        upd.has_abiogenesis_floor = true;
        upd.abiogenesis_floor = 999999U; // clamped to max_entities
        upd.has_base_temperature = true;
        upd.base_temperature = nan; // ignored
        sim.apply_live_climate(upd);

        CC_CHECK(!sim.config().enable_ecology);
        CC_CHECK(!sim.config().enable_reproduction);
        CC_CHECK(!sim.config().enable_social);
        CC_CHECK(!sim.config().enable_weather);
        CC_CHECK(sim.config().weather_mode == cc::WeatherMode::PinnedThunderstorm);
        CC_CHECK_NEAR(sim.config().weather_intensity, 3.0f, 1e-6f);
        CC_CHECK_EQ(sim.config().abiogenesis_floor, cfg.max_entities);
        CC_CHECK_NEAR(sim.config().base_temperature, cfg.base_temperature, 1e-6f);

        cc::LiveClimateUpdate upd2{};
        upd2.has_enable_ecology = true;
        upd2.enable_ecology = true;
        upd2.has_enable_reproduction = true;
        upd2.enable_reproduction = true;
        upd2.has_enable_social = true;
        upd2.enable_social = true;
        upd2.has_enable_weather = true;
        upd2.enable_weather = true;
        upd2.has_weather_mode = true;
        upd2.weather_mode = cc::WeatherMode::PinnedSnowStorm;
        upd2.has_weather_intensity = true;
        upd2.weather_intensity = -2.0f; // clamped to 0.0f
        sim.apply_live_climate(upd2);

        CC_CHECK(sim.config().enable_ecology);
        CC_CHECK(sim.config().enable_reproduction);
        CC_CHECK(sim.config().enable_social);
        CC_CHECK(sim.config().enable_weather);
        CC_CHECK(sim.config().weather_mode == cc::WeatherMode::PinnedSnowStorm);
        CC_CHECK_NEAR(sim.config().weather_intensity, 0.0f, 1e-6f);
        sim.step_n(2);
    }

    // 2. cull_in_radius (Bounded vs Toroidal seam wrap + matter conservation) and
    //    pick_entity_at (linear <= 64 & spatial_hash > 64 + miss + toroidal seam).
    for (cc::Topology topo : {cc::Topology::Bounded, cc::Topology::Toroidal}) {
        cc::WorldConfig cfg{};
        cfg.world_width = 256.0f;
        cfg.world_height = 256.0f;
        cfg.grid_width = 16;
        cfg.grid_height = 16;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = topo;
        cfg.seed = 9876ULL;
        cfg.num_threads = 1;
        cfg.max_entities = 256;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 16.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.enable_micro_fauna = false;

        cc::Simulation sim(cfg);
        auto spawn_at = [&](float x, float y) {
            cc::EntitySpawnDesc d{};
            d.x = x;
            d.y = y;
            d.radius = 4.0f;
            d.biomass = 1.25f;
            d.flags = cc::kEntityFlagAlive;
            return sim.spawn_entity(d);
        };

        const cc::EntityHandle h_left = spawn_at(6.0f, 128.0f);
        const cc::EntityHandle h_right = spawn_at(252.0f, 128.0f); // 10 units from h_left across Toroidal seam!
        const cc::EntityHandle h_far = spawn_at(128.0f, 128.0f);

        // Invalid pick_entity_at queries return kInvalidSlot.
        CC_CHECK_EQ(sim.pick_entity_at(6.0f, 128.0f, 0.0f), cc::EntityHandle::kInvalidSlot);
        CC_CHECK_EQ(sim.pick_entity_at(6.0f, 128.0f, -5.0f), cc::EntityHandle::kInvalidSlot);
        CC_CHECK_EQ(sim.pick_entity_at(std::numeric_limits<float>::quiet_NaN(), 128.0f, 10.0f), cc::EntityHandle::kInvalidSlot);
        CC_CHECK_EQ(sim.pick_entity_at(200.0f, 200.0f, 12.0f), cc::EntityHandle::kInvalidSlot);

        // Linear-path pick_entity_at (n <= 64).
        CC_CHECK_EQ(sim.pick_entity_at(7.0f, 128.0f, 5.0f), sim.entities().resolve_dense(h_left));
        if (topo == cc::Topology::Toroidal) {
            CC_CHECK_EQ(sim.pick_entity_at(1.0f, 128.0f, 4.0f), sim.entities().resolve_dense(h_right));
        } else {
            CC_CHECK_EQ(sim.pick_entity_at(0.5f, 128.0f, 1.0f), cc::EntityHandle::kInvalidSlot);
        }

        // Invalid cull_in_radius returns 0.
        CC_CHECK_EQ(sim.cull_in_radius(6.0f, 128.0f, 0.0f), 0U);
        CC_CHECK_EQ(sim.cull_in_radius(6.0f, 128.0f, std::numeric_limits<float>::quiet_NaN()), 0U);

        const double m0 = sim.compute_stats().total_matter;
        const uint32_t culled = sim.cull_in_radius(6.0f, 128.0f, 14.0f);
        if (topo == cc::Topology::Toroidal) {
            CC_CHECK_EQ(culled, 2U);
            CC_CHECK(!sim.entities().is_alive(h_left));
            CC_CHECK(!sim.entities().is_alive(h_right));
        } else {
            CC_CHECK_EQ(culled, 1U);
            CC_CHECK(!sim.entities().is_alive(h_left));
            CC_CHECK(sim.entities().is_alive(h_right));
        }
        CC_CHECK(sim.entities().is_alive(h_far));
        CC_CHECK_NEAR(sim.compute_stats().total_matter, m0, 1e-4);

        // Spatial-hash path for pick_entity_at (n > 64): step once so spatial_hash is populated for >64 entities.
        for (int k = 0; k < 70; ++k) {
            (void)spawn_at(40.0f + static_cast<float>(k % 10) * 18.0f, 40.0f + static_cast<float>(k / 10) * 18.0f);
        }
        const cc::EntityHandle h_target = spawn_at(220.0f, 220.0f);
        sim.step();
        const uint32_t d_target = sim.entities().resolve_dense(h_target);
        CC_CHECK(d_target != cc::EntityHandle::kInvalidSlot);
        const uint32_t picked = sim.pick_entity_at(sim.entities().x[d_target], sim.entities().y[d_target], 8.0f);
        CC_CHECK_EQ(picked, d_target);
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_thread_pool_edge_cases);
    CC_RUN_TEST(test_determinism_across_threads_and_topologies);
    CC_RUN_TEST(test_closed_system_matter_conservation_and_containment);
    CC_RUN_TEST(test_empty_single_and_invalid_config);
    CC_RUN_TEST(test_3d_presets_origins_habitat_stats_and_determinism);
    CC_RUN_TEST(test_ecosystem_sustains_population_and_reproduction);
    CC_RUN_TEST(test_milestone_c_world_objects_carrying_shelter_and_conservation);
    CC_RUN_TEST(test_milestone_c_query_circle_carry_rock_and_egg_parent_death);
    CC_RUN_TEST(test_milestone_d_courtship_social_learning_and_cleaner_symbiosis);
    CC_RUN_TEST(test_god_mode_inspection_and_live_climate_api);
    return cc_test::summary("test_simulation");
}
