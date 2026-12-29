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

    pool.parallel_for(0, 1, 1, [&](size_t b, size_t e) {
        CC_CHECK_EQ(b, 0U);
        CC_CHECK_EQ(e, 1U);
        ++touched;
    });
    CC_CHECK_EQ(touched, 1);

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

} // namespace

int main() {
    CC_RUN_TEST(test_thread_pool_edge_cases);
    CC_RUN_TEST(test_determinism_across_threads_and_topologies);
    CC_RUN_TEST(test_closed_system_matter_conservation_and_containment);
    CC_RUN_TEST(test_empty_single_and_invalid_config);
    CC_RUN_TEST(test_3d_presets_origins_habitat_stats_and_determinism);
    CC_RUN_TEST(test_ecosystem_sustains_population_and_reproduction);
    return cc_test::summary("test_simulation");
}
