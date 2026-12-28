#include "test_framework.hpp"

#include "cc/field_grid.hpp"
#include "cc/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

void test_matter_conservation_and_non_negativity(cc::Topology topology) {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.topology = topology;
    cfg.seed = 2026ULL;
    cfg.rock_threshold = 0.62f; // Guarantee plenty of rock barriers to test zero-flux rock boundaries.
    cfg.nutrient_diffusion = 0.18f;
    cfg.plant_growth_rate = 0.25f;
    cfg.detritus_decay_rate = 0.15f;
    cfg.dt = 0.05f;

    cc::FieldGrid grid;
    grid.init(cfg);

    // Seed uneven nutrient hotspots and detritus piles on passable cells.
    uint32_t rock_count = 0;
    for (uint32_t y = 0; y < grid.height(); ++y) {
        for (uint32_t x = 0; x < grid.width(); ++x) {
            const uint32_t idx = y * grid.width() + x;
            if (grid.rock_mask()[idx] != 0U) {
                ++rock_count;
            } else if ((x + y) % 7 == 0) {
                grid.detritus_mut()[idx] += 3.5f;
                grid.dissolved_nutrient_mut()[idx] += 2.0f;
            }
        }
    }
    CC_CHECK(rock_count > 0U);
    CC_CHECK(grid.passable_cell_count() > 0U);

    const cc::MatterSummary before = grid.compute_matter_summary();
    CC_CHECK(before.total() > 0.0);

    cc::ThreadPool pool(4);
    for (uint64_t t = 0; t < 250; ++t) {
        grid.step(t, cfg.dt, &pool);
    }

    const cc::MatterSummary after = grid.compute_matter_summary();

    // Detritus should have decayed significantly and plants should have grown.
    CC_CHECK(after.detritus < before.detritus * 0.5);
    CC_CHECK(after.plant_biomass > before.plant_biomass);

    // Total matter must be strictly conserved to tight floating-point tolerance.
    const double rel_err = std::abs(after.total() - before.total()) / before.total();
    CC_CHECK(rel_err < 1e-5);

    // Non-negativity and strict rock isolation.
    for (uint32_t i = 0; i < grid.cell_count(); ++i) {
        CC_CHECK(grid.dissolved_nutrient()[i] >= 0.0f);
        CC_CHECK(grid.plant_biomass()[i] >= 0.0f);
        CC_CHECK(grid.detritus()[i] >= 0.0f);
        if (grid.rock_mask()[i] != 0U) {
            CC_CHECK_EQ(grid.dissolved_nutrient()[i], 0.0f);
            CC_CHECK_EQ(grid.plant_biomass()[i], 0.0f);
            CC_CHECK_EQ(grid.detritus()[i], 0.0f);
            CC_CHECK_EQ(grid.sunlight()[i], 0.0f);
            CC_CHECK_EQ(grid.flow_vx()[i], 0.0f);
            CC_CHECK_EQ(grid.flow_vy()[i], 0.0f);
        }
    }
}

void test_matter_conservation_both_topologies() {
    test_matter_conservation_and_non_negativity(cc::Topology::Toroidal);
    test_matter_conservation_and_non_negativity(cc::Topology::Bounded);
}

void test_cycles_and_curl_flow_divergence() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.topology = cc::Topology::Toroidal;
    cfg.rock_threshold = 2.0f; // Open water (no rocks) to verify discrete curl-free divergence.
    cfg.day_length_ticks = 100;
    cfg.season_length_ticks = 400;
    cfg.current_strength = 20.0f;

    cc::FieldGrid grid;
    grid.init(cfg);

    // Verify discrete divergence du/dx + dv/dy == 0 for curl of streamfunction in open water.
    const int w = static_cast<int>(grid.width());
    const int h = static_cast<int>(grid.height());
    double max_div = 0.0;
    double max_spd = 0.0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float u_xp = grid.flow_vx()[grid.index_of(x + 1, y)];
            const float u_xm = grid.flow_vx()[grid.index_of(x - 1, y)];
            const float v_yp = grid.flow_vy()[grid.index_of(x, y + 1)];
            const float v_ym = grid.flow_vy()[grid.index_of(x, y - 1)];
            const double div = std::abs(0.5 * (u_xp - u_xm) + 0.5 * (v_yp - v_ym));
            max_div = std::max(max_div, div);

            const uint32_t idx = grid.index_of(x, y);
            const double spd = std::hypot(grid.flow_vx()[idx], grid.flow_vy()[idx]);
            max_spd = std::max(max_spd, spd);
        }
    }
    CC_CHECK_NEAR(max_spd, 20.0, 1e-3);
    CC_CHECK(max_div < 1e-4);

    // Verify day/night & season cycles oscillate properly.
    grid.step(25, 0.05f); // Day peak
    const float sun_day = grid.cycle_state().global_sunlight;
    grid.step(75, 0.05f); // Night trough
    const float sun_night = grid.cycle_state().global_sunlight;
    CC_CHECK(sun_day > 0.6f);
    CC_CHECK_NEAR(sun_night, 0.02f, 1e-4);

    grid.step(100, 0.05f); // Summer peak (season_phase = 0.25)
    const float temp_summer = grid.cycle_state().global_temp_offset;
    grid.step(300, 0.05f); // Winter trough (season_phase = 0.75)
    const float temp_winter = grid.cycle_state().global_temp_offset;
    CC_CHECK(temp_summer > temp_winter + 10.0f);
}

void test_pheromone_diffusion_decay_and_gradient() {
    cc::WorldConfig cfg{};
    cfg.world_width = 320.0f;
    cfg.world_height = 320.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.topology = cc::Topology::Toroidal;
    cfg.rock_threshold = 2.0f; // Open water
    cfg.dt = 0.05f;

    cc::FieldGrid grid;
    grid.init(cfg);

    // Emit pheromone near the toroidal seam x=5 (cell 0), y=160 (cell 16).
    grid.emit_pheromone(0, 5.0f, 165.0f, 10.0f);
    const float peak_before = grid.sample_pheromone(0, 5.0f, 165.0f);
    CC_CHECK(peak_before > 9.0f);

    for (uint64_t t = 0; t < 20; ++t) {
        grid.step(t, cfg.dt);
    }

    // Should have diffused across toroidal wrap boundary into x=315 (cell 31) and decayed.
    const float peak_after = grid.sample_pheromone(0, 5.0f, 165.0f);
    const float wrapped_nb = grid.sample_pheromone(0, 315.0f, 165.0f);
    CC_CHECK(peak_after < peak_before);
    CC_CHECK(wrapped_nb > 0.01f);

    // Gradient slightly to the right of source (x=20) should point left (negative x) toward source at x=5.
    const cc::Vec2 grad = grid.sample_pheromone_gradient(0, 20.0f, 165.0f);
    CC_CHECK(grad.x < -1e-4f);
}

void test_graze_and_detritus_rock_fallback() {
    cc::WorldConfig cfg{};
    cfg.world_width = 256.0f;
    cfg.world_height = 256.0f;
    cfg.grid_width = 16;
    cfg.grid_height = 16;
    cfg.rock_threshold = 0.58f;

    cc::FieldGrid grid;
    grid.init(cfg);

    // Find a rock cell and verify deposit_detritus still conserves matter via nearest passable fallback.
    int rock_x = -1, rock_y = -1;
    for (uint32_t y = 0; y < grid.height(); ++y) {
        for (uint32_t x = 0; x < grid.width(); ++x) {
            if (grid.is_rock_cell(static_cast<int>(x), static_cast<int>(y))) {
                rock_x = static_cast<int>(x);
                rock_y = static_cast<int>(y);
                break;
            }
        }
        if (rock_x >= 0) break;
    }
    CC_CHECK(rock_x >= 0);

    const double before = grid.compute_matter_summary().total();
    const float wx = (static_cast<float>(rock_x) + 0.5f) * grid.cell_width();
    const float wy = (static_cast<float>(rock_y) + 0.5f) * grid.cell_height();
    CC_CHECK(grid.deposit_detritus(wx, wy, 4.25f));
    const double after = grid.compute_matter_summary().total();
    CC_CHECK_NEAR(after - before, 4.25, 1e-4);

    // Grazing on rock returns 0.
    CC_CHECK_EQ(grid.graze_plant(wx, wy, 1.0f), 0.0f);

    // Non-finite inputs must be safely rejected without poisoning the grid.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CC_CHECK_EQ(grid.graze_plant(16.0f, 16.0f, nan), 0.0f);
    CC_CHECK_EQ(grid.graze_plant(16.0f, 16.0f, inf), 0.0f);
    CC_CHECK(!grid.deposit_detritus(16.0f, 16.0f, nan));
    CC_CHECK(!grid.deposit_detritus(16.0f, 16.0f, inf));
    grid.emit_pheromone(0, 16.0f, 16.0f, nan);
    grid.emit_pheromone(0, 16.0f, 16.0f, inf);
    CC_CHECK(std::isfinite(grid.compute_matter_summary().total()));
    CC_CHECK(std::isfinite(grid.sample_pheromone(0, 16.0f, 16.0f)));
}

void test_rectangular_grid_curl_flow_divergence() {
    cc::WorldConfig cfg{};
    cfg.world_width = 640.0f;
    cfg.world_height = 320.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.topology = cc::Topology::Toroidal;
    cfg.rock_threshold = 2.0f; // Open water
    cfg.current_strength = 16.0f;

    cc::FieldGrid grid;
    grid.init(cfg);

    const int w = static_cast<int>(grid.width());
    const int h = static_cast<int>(grid.height());
    const double inv_2dx = 0.5 / static_cast<double>(grid.cell_width());
    const double inv_2dy = 0.5 / static_cast<double>(grid.cell_height());
    double max_div = 0.0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double du_dx = (static_cast<double>(grid.flow_vx()[grid.index_of(x + 1, y)]) -
                                  static_cast<double>(grid.flow_vx()[grid.index_of(x - 1, y)])) * inv_2dx;
            const double dv_dy = (static_cast<double>(grid.flow_vy()[grid.index_of(x, y + 1)]) -
                                  static_cast<double>(grid.flow_vy()[grid.index_of(x, y - 1)])) * inv_2dy;
            max_div = std::max(max_div, std::abs(du_dx + dv_dy));
        }
    }
    CC_CHECK(max_div < 1e-4);
}

} // namespace

int main() {
    CC_RUN_TEST(test_matter_conservation_both_topologies);
    CC_RUN_TEST(test_cycles_and_curl_flow_divergence);
    CC_RUN_TEST(test_pheromone_diffusion_decay_and_gradient);
    CC_RUN_TEST(test_graze_and_detritus_rock_fallback);
    CC_RUN_TEST(test_rectangular_grid_curl_flow_divergence);
    return cc_test::summary("test_field_grid");
}
