#include "test_framework.hpp"

#include "cc/field_grid.hpp"
#include "cc/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {

constexpr std::array<cc::MapPreset, 6> kAllPresets = {
    cc::MapPreset::Archipelago,
    cc::MapPreset::RiverDelta,
    cc::MapPreset::VolcanicAtoll,
    cc::MapPreset::AlpineLakes,
    cc::MapPreset::CanyonOasis,
    cc::MapPreset::Continent,
};

uint64_t hash_grid(const cc::FieldGrid& grid) {
    cc::StateHasher h;
    grid.hash_state(h);
    return h.finish();
}

// Verifies that flow direction (ux, uy) from cell center (x, y) descends immediately
// (one-sided bilinear directional derivative dh/ds < 0 at s = 0+), never climbs at small
// intermediate steps, and is strictly below z at probe_step = 0.5 * min(cell_w, cell_h).
bool flow_descends_strictly(
    const cc::FieldGrid& grid,
    uint32_t x,
    uint32_t y,
    float ux,
    float uy
) {
    const uint32_t w = grid.width();
    const uint32_t h = grid.height();
    const bool toroidal = (grid.topology() == cc::Topology::Toroidal);
    const float z = grid.elevation()[static_cast<size_t>(y) * w + x];

    double dz_x = 0.0;
    if (ux > 0.0f) {
        const uint32_t nx = toroidal ? ((x + 1U) % w) : std::min(w - 1U, x + 1U);
        dz_x = static_cast<double>(grid.elevation()[static_cast<size_t>(y) * w + nx]) - static_cast<double>(z);
    } else if (ux < 0.0f) {
        const uint32_t nx = toroidal ? ((x + w - 1U) % w) : (x > 0U ? (x - 1U) : 0U);
        dz_x = static_cast<double>(grid.elevation()[static_cast<size_t>(y) * w + nx]) - static_cast<double>(z);
    }
    double dz_y = 0.0;
    if (uy > 0.0f) {
        const uint32_t ny = toroidal ? ((y + 1U) % h) : std::min(h - 1U, y + 1U);
        dz_y = static_cast<double>(grid.elevation()[static_cast<size_t>(ny) * w + x]) - static_cast<double>(z);
    } else if (uy < 0.0f) {
        const uint32_t ny = toroidal ? ((y + h - 1U) % h) : (y > 0U ? (y - 1U) : 0U);
        dz_y = static_cast<double>(grid.elevation()[static_cast<size_t>(ny) * w + x]) - static_cast<double>(z);
    }
    const double dh_ds_0 =
        dz_x * (std::abs(static_cast<double>(ux)) / static_cast<double>(grid.cell_width())) +
        dz_y * (std::abs(static_cast<double>(uy)) / static_cast<double>(grid.cell_height()));
    if (!(dh_ds_0 < 0.0)) {
        return false;
    }

    const float cell_wx = (static_cast<float>(x) + 0.5f) * grid.cell_width();
    const float cell_wy = (static_cast<float>(y) + 0.5f) * grid.cell_height();
    const float probe_step = 0.5f * std::min(grid.cell_width(), grid.cell_height());
    const float h_small = grid.sample_height(
        cell_wx + ux * (0.05f * probe_step),
        cell_wy + uy * (0.05f * probe_step)
    );
    const float h_half = grid.sample_height(
        cell_wx + ux * probe_step,
        cell_wy + uy * probe_step
    );
    return h_small <= z && h_half < z;
}

void test_3d_math_and_config_validation() {
    // Vec3 arithmetic, dot, cross, length, safe normalized
    const cc::Vec3 a{3.0f, 4.0f, 0.0f};
    const cc::Vec3 b{0.0f, 0.0f, 2.0f};
    CC_CHECK_NEAR(a.length(), 5.0f, 1e-5f);
    CC_CHECK_NEAR(cc::dot(a, b), 0.0f, 1e-5f);
    const cc::Vec3 c = cc::cross(a, b);
    CC_CHECK_NEAR(c.x, 8.0f, 1e-5f);
    CC_CHECK_NEAR(c.y, -6.0f, 1e-5f);
    CC_CHECK_NEAR(c.z, 0.0f, 1e-5f);
    const cc::Vec3 an = a.normalized();
    CC_CHECK_NEAR(an.x, 0.6f, 1e-5f);
    CC_CHECK_NEAR(an.y, 0.8f, 1e-5f);
    CC_CHECK_NEAR(an.length(), 1.0f, 1e-5f);

    // Safe normalized on zero, tiny, NaN, Inf, and large finite vectors (no float overflow)
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const cc::Vec3 fb{0.0f, 0.0f, 1.0f};
    CC_CHECK_NEAR((cc::Vec3{0.0f, 0.0f, 0.0f}.normalized(fb).z), 1.0f, 1e-6f);
    CC_CHECK_NEAR((cc::Vec3{1e-10f, 0.0f, 0.0f}.normalized(fb).z), 1.0f, 1e-6f);
    CC_CHECK_NEAR((cc::Vec3{nan, 1.0f, 0.0f}.normalized(fb).z), 1.0f, 1e-6f);
    CC_CHECK_NEAR((cc::Vec3{inf, 0.0f, 0.0f}.normalized(fb).z), 1.0f, 1e-6f);
    const cc::Vec3 huge_n = cc::Vec3{1e20f, 0.0f, 0.0f}.normalized(fb);
    CC_CHECK_NEAR(huge_n.x, 1.0f, 1e-5f);
    CC_CHECK_NEAR(huge_n.z, 0.0f, 1e-5f);

    // Quat & Mat3 basis, Euler yaw/pitch/roll, composition, and normalization
    const cc::Quat qi = cc::Quat::identity();
    CC_CHECK_NEAR(qi.forward().x, 1.0f, 1e-5f);
    CC_CHECK_NEAR(qi.right().y, -1.0f, 1e-5f);
    CC_CHECK_NEAR(qi.up().z, 1.0f, 1e-5f);

    // Pure yaw +90 deg turns forward (+X) to +Y
    const cc::Quat q_yaw = cc::Quat::from_euler_yxz(0.5f * cc::kPi, 0.0f, 0.0f);
    CC_CHECK_NEAR(q_yaw.forward().x, 0.0f, 1e-5f);
    CC_CHECK_NEAR(q_yaw.forward().y, 1.0f, 1e-5f);
    CC_CHECK_NEAR(q_yaw.forward().z, 0.0f, 1e-5f);
    CC_CHECK_NEAR(q_yaw.up().z, 1.0f, 1e-5f);

    // Pure positive pitch tilts nose UP (+Z)
    const cc::Quat q_pitch = cc::Quat::from_euler_yxz(0.0f, 0.5f * cc::kPi, 0.0f);
    CC_CHECK_NEAR(q_pitch.forward().x, 0.0f, 1e-5f);
    CC_CHECK_NEAR(q_pitch.forward().z, 1.0f, 1e-5f);
    CC_CHECK_NEAR(q_pitch.right().y, -1.0f, 1e-5f);

    // Pure positive roll banks right wing down (-Z)
    const cc::Quat q_roll = cc::Quat::from_euler_yxz(0.0f, 0.0f, 0.5f * cc::kPi);
    CC_CHECK_NEAR(q_roll.forward().x, 1.0f, 1e-5f);
    CC_CHECK_NEAR(q_roll.right().z, -1.0f, 1e-5f);
    CC_CHECK_NEAR(q_roll.up().y, -1.0f, 1e-5f);

    // Combined Euler rotation: verify orthonormality, right-handedness, Mat3 parity, and conjugate inverse
    const cc::Quat q = cc::Quat::from_euler_yxz(0.73f, -0.31f, 0.44f);
    const cc::Vec3 f = q.forward();
    const cc::Vec3 r = q.right();
    const cc::Vec3 u = q.up();
    CC_CHECK_NEAR(f.length(), 1.0f, 1e-5f);
    CC_CHECK_NEAR(r.length(), 1.0f, 1e-5f);
    CC_CHECK_NEAR(u.length(), 1.0f, 1e-5f);
    CC_CHECK_NEAR(cc::dot(f, r), 0.0f, 1e-5f);
    CC_CHECK_NEAR(cc::dot(f, u), 0.0f, 1e-5f);
    CC_CHECK_NEAR(cc::dot(r, u), 0.0f, 1e-5f);
    const cc::Vec3 rx_f = cc::cross(r, f);
    CC_CHECK_NEAR(rx_f.x, u.x, 1e-5f);
    CC_CHECK_NEAR(rx_f.y, u.y, 1e-5f);
    CC_CHECK_NEAR(rx_f.z, u.z, 1e-5f);

    const cc::Mat3 m = cc::Mat3::from_euler_yxz(0.73f, -0.31f, 0.44f);
    const cc::Vec3 v{1.5f, -2.25f, 0.75f};
    const cc::Vec3 vq = q.rotate_vec(v);
    const cc::Vec3 vm = m.rotate_vec(v);
    CC_CHECK_NEAR(vq.x, vm.x, 1e-5f);
    CC_CHECK_NEAR(vq.y, vm.y, 1e-5f);
    CC_CHECK_NEAR(vq.z, vm.z, 1e-5f);
    const cc::Vec3 v_back = q.conjugate().rotate_vec(vq);
    CC_CHECK_NEAR(v_back.x, v.x, 1e-5f);
    CC_CHECK_NEAR(v_back.y, v.y, 1e-5f);
    CC_CHECK_NEAR(v_back.z, v.z, 1e-5f);
    const cc::Vec3 m_back = m.transpose().rotate_vec(vm);
    CC_CHECK_NEAR(m_back.x, v.x, 1e-5f);
    CC_CHECK_NEAR(m_back.y, v.y, 1e-5f);
    CC_CHECK_NEAR(m_back.z, v.z, 1e-5f);

    // Gimbal-lock pitches (+pi/2 and -pi/2) remain orthonormal and match Mat3
    for (float p : {0.5f * cc::kPi, -0.5f * cc::kPi}) {
        const cc::Quat qg = cc::Quat::from_euler_yxz(1.1f, p, -0.6f);
        const cc::Mat3 mg = cc::Mat3::from_euler_yxz(1.1f, p, -0.6f);
        CC_CHECK_NEAR(qg.forward().z, p > 0.0f ? 1.0f : -1.0f, 1e-5f);
        CC_CHECK_NEAR(qg.forward().length(), 1.0f, 1e-5f);
        CC_CHECK_NEAR(qg.right().length(), 1.0f, 1e-5f);
        CC_CHECK_NEAR(qg.up().length(), 1.0f, 1e-5f);
        CC_CHECK_NEAR(cc::dot(qg.right(), qg.up()), 0.0f, 1e-5f);
        const cc::Vec3 rv1 = qg.rotate_vec(v);
        const cc::Vec3 rv2 = mg.rotate_vec(v);
        CC_CHECK_NEAR(rv1.x, rv2.x, 1e-5f);
        CC_CHECK_NEAR(rv1.y, rv2.y, 1e-5f);
        CC_CHECK_NEAR(rv1.z, rv2.z, 1e-5f);
    }

    // Deterministic hemisphere canonicalization: q and -q normalize identically
    const cc::Quat neg_q{-q.w, -q.x, -q.y, -q.z};
    const cc::Quat n1 = q.normalized();
    const cc::Quat n2 = neg_q.normalized();
    CC_CHECK_EQ(n1.w, n2.w);
    CC_CHECK_EQ(n1.x, n2.x);
    CC_CHECK_EQ(n1.y, n2.y);
    CC_CHECK_EQ(n1.z, n2.z);

    // Zero/NaN quaternion safely normalizes to identity
    const cc::Quat q_zero = cc::Quat{0.0f, 0.0f, 0.0f, 0.0f}.normalized();
    CC_CHECK_EQ(q_zero.w, 1.0f);
    const cc::Quat q_nan = cc::Quat{nan, 0.0f, 0.0f, 0.0f}.normalized();
    CC_CHECK_EQ(q_nan.w, 1.0f);

    // Default 4096x4096 WorldConfig & validation
    cc::WorldConfig cfg{};
    CC_CHECK_NEAR(cfg.world_width, 4096.0f, 1e-5f);
    CC_CHECK_NEAR(cfg.world_height, 4096.0f, 1e-5f);
    CC_CHECK_EQ(cfg.grid_width, 256U);
    CC_CHECK_EQ(cfg.grid_height, 256U);
    CC_CHECK(cfg.topology == cc::Topology::Bounded);
    CC_CHECK(cfg.map_preset == cc::MapPreset::Continent);
    CC_CHECK(cfg.biome_target == cc::BiomeTarget::Diverse);
    CC_CHECK(cfg.start_origin == cc::StartOrigin::MultiHabitat);
    CC_CHECK(cfg.enable_weather);
    CC_CHECK(cfg.weather_mode == cc::WeatherMode::Dynamic);
    CC_CHECK_NEAR(cfg.weather_intensity, 1.0f, 1e-6f);
    CC_CHECK_NEAR(cfg.sea_level, 0.42f, 1e-6f);
    CC_CHECK_NEAR(cfg.terrain_height_scale, 160.0f, 1e-6f);
    CC_CHECK_EQ(cfg.max_entities, 65536U);
    CC_CHECK_EQ(cfg.initial_entities, 2000U);
    CC_CHECK_EQ(cfg.max_micro_fauna, 6144U);
    CC_CHECK_EQ(cfg.initial_micro_fauna, 2400U);
    CC_CHECK(!cfg.validate().has_value());

    cc::WorldConfig bad = cfg;
    bad.sea_level = 1.5f;
    CC_CHECK(bad.validate().has_value());
    bad = cfg;
    bad.terrain_height_scale = 0.0f;
    CC_CHECK(bad.validate().has_value());
    bad = cfg;
    bad.gravity = -1.0f;
    CC_CHECK(bad.validate().has_value());
    bad = cfg;
    bad.erosion_droplets = 5000000U;
    CC_CHECK(bad.validate().has_value());
    bad = cfg;
    bad.weather_intensity = 4.0f;
    CC_CHECK(bad.validate().has_value());
    bad = cfg;
    bad.biome_target = static_cast<cc::BiomeTarget>(99U);
    CC_CHECK(bad.validate().has_value());
    bad = cfg;
    bad.weather_mode = static_cast<cc::WeatherMode>(99U);
    CC_CHECK(bad.validate().has_value());

    // Exhaustive WorldConfig::validate() invalid-case and exact-boundary checks.
    auto check_invalid = [&](auto mutator) {
        cc::WorldConfig wc = cfg;
        mutator(wc);
        CC_CHECK(wc.validate().has_value());
    };
    auto check_valid = [&](auto mutator) {
        cc::WorldConfig wc = cfg;
        mutator(wc);
        CC_CHECK(!wc.validate().has_value());
    };

    // Spatial dimensions & grid bounds
    check_invalid([](auto& wc) { wc.world_width = 0.0f; });
    check_invalid([](auto& wc) { wc.world_width = -1.0f; });
    check_invalid([&](auto& wc) { wc.world_width = nan; });
    check_invalid([&](auto& wc) { wc.world_width = inf; });
    check_invalid([](auto& wc) { wc.world_width = 65536.1f; });
    check_valid([](auto& wc) { wc.world_width = 65536.0f; wc.spatial_cell_size = 64.0f; });
    check_invalid([](auto& wc) { wc.world_height = 0.0f; });
    check_invalid([](auto& wc) { wc.world_height = 65536.1f; });
    check_valid([](auto& wc) { wc.world_height = 65536.0f; wc.spatial_cell_size = 64.0f; });
    check_invalid([](auto& wc) { wc.grid_width = 3U; });
    check_invalid([](auto& wc) { wc.grid_height = 3U; });
    check_valid([](auto& wc) { wc.grid_width = 4U; wc.grid_height = 4U; });
    check_invalid([](auto& wc) { wc.grid_width = 4097U; wc.grid_height = 4096U; });
    check_valid([](auto& wc) { wc.grid_width = 4096U; wc.grid_height = 4096U; });
    check_invalid([](auto& wc) { wc.spatial_cell_size = 0.0f; });
    check_invalid([&](auto& wc) { wc.spatial_cell_size = nan; });
    check_invalid([](auto& wc) { wc.world_width = 4096.0f; wc.spatial_cell_size = 0.05f; }); // est_cols > 65536
    check_invalid([](auto& wc) { wc.world_height = 4096.0f; wc.spatial_cell_size = 0.05f; }); // est_rows > 65536
    check_invalid([](auto& wc) { wc.world_width = 4096.0f; wc.world_height = 4097.0f; wc.spatial_cell_size = 1.0f; });
    check_valid([](auto& wc) { wc.world_width = 4096.0f; wc.world_height = 4096.0f; wc.spatial_cell_size = 1.0f; });

    // Execution, entities & multi-rate strides
    check_invalid([](auto& wc) { wc.dt = 0.0f; });
    check_invalid([&](auto& wc) { wc.dt = nan; });
    check_invalid([](auto& wc) { wc.max_entities = 0U; wc.initial_entities = 0U; });
    check_invalid([](auto& wc) { wc.max_entities = 100U; wc.initial_entities = 101U; });
    check_valid([](auto& wc) { wc.max_entities = 100U; wc.initial_entities = 100U; });
    check_invalid([](auto& wc) { wc.determinism_mode = static_cast<cc::DeterminismMode>(2U); });
    check_valid([](auto& wc) { wc.determinism_mode = cc::DeterminismMode::StrictBitwise; });
    check_invalid([](auto& wc) { wc.perception_stride_ticks = 0U; });
    check_invalid([](auto& wc) { wc.perception_stride_ticks = 17U; });
    check_invalid([](auto& wc) { wc.field_step_interval_ticks = 0U; });
    check_invalid([](auto& wc) { wc.field_step_interval_ticks = 17U; });
    check_invalid([](auto& wc) { wc.brain_cruise_stride_ticks = 0U; });
    check_invalid([](auto& wc) { wc.brain_cruise_stride_ticks = 9U; });
    check_invalid([](auto& wc) { wc.fk_cruise_stride_ticks = 0U; });
    check_invalid([](auto& wc) { wc.fk_cruise_stride_ticks = 9U; });
    check_valid([](auto& wc) {
        wc.perception_stride_ticks = 16U;
        wc.field_step_interval_ticks = 16U;
        wc.brain_cruise_stride_ticks = 8U;
        wc.fk_cruise_stride_ticks = 8U;
    });

    // Terrain, enums, weather, cycles & 3D physics
    check_invalid([](auto& wc) { wc.map_preset = static_cast<cc::MapPreset>(6U); });
    check_invalid([](auto& wc) { wc.start_origin = static_cast<cc::StartOrigin>(2U); });
    check_invalid([](auto& wc) { wc.weather_intensity = -0.01f; });
    check_invalid([](auto& wc) { wc.weather_intensity = 3.01f; });
    check_valid([](auto& wc) { wc.weather_intensity = 0.0f; });
    check_valid([](auto& wc) { wc.weather_intensity = 3.0f; });
    check_invalid([](auto& wc) { wc.sea_level = -0.01f; });
    check_invalid([](auto& wc) { wc.sea_level = 1.01f; });
    check_valid([](auto& wc) { wc.sea_level = 0.0f; });
    check_valid([](auto& wc) { wc.sea_level = 1.0f; });
    check_invalid([&](auto& wc) { wc.terrain_height_scale = nan; });
    check_invalid([](auto& wc) { wc.erosion_droplets = 2000001U; });
    check_valid([](auto& wc) { wc.erosion_droplets = 2000000U; });
    check_invalid([](auto& wc) { wc.buoyancy_strength = -1.0f; });
    check_invalid([](auto& wc) { wc.water_drag = -0.1f; });
    check_invalid([](auto& wc) { wc.ground_friction = -0.1f; });
    check_invalid([](auto& wc) { wc.oxygen_drain_rate = -0.1f; });
    check_invalid([](auto& wc) { wc.desiccation_rate = -0.1f; });
    check_invalid([&](auto& wc) { wc.rock_threshold = inf; });
    check_invalid([&](auto& wc) { wc.base_temperature = nan; });
    check_valid([](auto& wc) { wc.base_temperature = -15.0f; });
    check_invalid([&](auto& wc) { wc.temp_lat_gradient = nan; });
    check_invalid([&](auto& wc) { wc.temp_season_amp = inf; });
    check_invalid([&](auto& wc) { wc.temp_day_amp = nan; });
    check_invalid([](auto& wc) { wc.day_length_ticks = 0ULL; });
    check_invalid([](auto& wc) { wc.season_length_ticks = 0ULL; });
    check_valid([](auto& wc) { wc.day_length_ticks = 1ULL; wc.season_length_ticks = 1ULL; });

    // Nutrient, flow, pheromones
    check_invalid([](auto& wc) { wc.initial_plant_biomass = -0.1f; });
    check_invalid([](auto& wc) { wc.plant_carrying_capacity = -0.1f; });
    check_invalid([](auto& wc) { wc.plant_growth_rate = -0.1f; });
    check_invalid([](auto& wc) { wc.detritus_decay_rate = -0.1f; });
    check_invalid([](auto& wc) { wc.nutrient_diffusion = -0.1f; });
    check_invalid([](auto& wc) { wc.nutrient_advection = -0.1f; });
    check_invalid([](auto& wc) { wc.detritus_advection = -0.1f; });
    check_invalid([](auto& wc) { wc.current_strength = -0.1f; });
    check_invalid([](auto& wc) { wc.flow_drag = -0.1f; });
    for (int ch = 0; ch < 3; ++ch) {
        check_invalid([ch](auto& wc) { wc.pheromone_diffusion[ch] = -0.01f; });
        check_invalid([ch](auto& wc) { wc.pheromone_decay[ch] = -0.01f; });
    }

    // Entity physics, vision, restitution & ecology
    check_invalid([](auto& wc) { wc.entity_radius = 0.0f; });
    check_invalid([](auto& wc) { wc.hex_cell_radius = 0.0f; });
    check_invalid([](auto& wc) { wc.sensor_radius = -1.0f; });
    check_invalid([](auto& wc) { wc.eye_vision_range = -1.0f; });
    check_invalid([](auto& wc) { wc.eye_half_fov = 0.0f; });
    check_invalid([](auto& wc) { wc.eye_half_fov = cc::kPi + 0.01f; });
    check_valid([](auto& wc) { wc.eye_half_fov = cc::kPi; });
    check_invalid([](auto& wc) { wc.max_speed = -1.0f; });
    check_invalid([](auto& wc) { wc.max_omega = -1.0f; });
    check_invalid([](auto& wc) { wc.linear_drag = -1.0f; });
    check_invalid([](auto& wc) { wc.angular_drag = -1.0f; });
    check_invalid([](auto& wc) { wc.restitution = -0.01f; });
    check_invalid([](auto& wc) { wc.restitution = 1.01f; });
    check_valid([](auto& wc) { wc.restitution = 1.0f; });
    check_invalid([](auto& wc) { wc.basal_energy_burn = -0.1f; });
    check_invalid([](auto& wc) { wc.mouth_bite_energy_gain = -0.1f; });
    check_invalid([](auto& wc) { wc.spore_launch_speed = -0.1f; });

    // Genetics, reproduction & abiogenesis
    check_invalid([](auto& wc) { wc.mutation_rate_scale = -0.1f; });
    check_invalid([](auto& wc) { wc.sexual_energy_cost_scale = 0.0f; });
    check_invalid([](auto& wc) { wc.sexual_energy_cost_scale = 2.01f; });
    check_valid([](auto& wc) { wc.sexual_energy_cost_scale = 2.0f; });
    check_invalid([](auto& wc) { wc.repro_min_energy = -0.1f; });
    check_invalid([](auto& wc) { wc.mating_distance_threshold = -0.1f; });
    check_invalid([](auto& wc) { wc.speciation_threshold = -0.1f; });
    check_invalid([](auto& wc) { wc.abiogenesis_interval_ticks = 0U; });
    check_invalid([](auto& wc) { wc.abiogenesis_batch = 0U; });

    // Socialization
    check_invalid([](auto& wc) { wc.social_radius = -1.0f; });
    check_invalid([](auto& wc) { wc.max_group_size = 1U; });
    check_valid([](auto& wc) { wc.max_group_size = 2U; });
    check_invalid([](auto& wc) { wc.social_update_interval_ticks = 0U; });
    check_invalid([](auto& wc) { wc.pack_flank_damage_bonus = -0.1f; });
    check_invalid([](auto& wc) { wc.pack_flank_damage_cap = -0.1f; });
    check_invalid([](auto& wc) { wc.dominance_spar_damage_scale = -0.1f; });
    check_invalid([](auto& wc) { wc.dominance_spar_damage_scale = 1.01f; });
    check_valid([](auto& wc) { wc.dominance_spar_damage_scale = 1.0f; });
    check_invalid([](auto& wc) { wc.parental_feed_rate = -0.1f; });
    check_invalid([](auto& wc) { wc.parental_biomass_feed_rate = -0.1f; });

    // Aerodynamics & micro-fauna
    check_invalid([](auto& wc) { wc.aero_lift_scale = -0.1f; });
    check_invalid([](auto& wc) { wc.aero_flap_scale = -0.1f; });
    check_invalid([](auto& wc) { wc.aero_updraft_scale = -0.1f; });
    check_invalid([](auto& wc) { wc.wing_energy_cost = -0.1f; });
    check_invalid([](auto& wc) { wc.micro_eat_energy_scale = -0.1f; });
    check_invalid([](auto& wc) { wc.max_micro_fauna = 524289U; });
    check_invalid([](auto& wc) { wc.max_micro_fauna = 100U; wc.initial_micro_fauna = 101U; });
    check_valid([](auto& wc) { wc.max_micro_fauna = 524288U; wc.initial_micro_fauna = 524288U; });

    // World objects & tides
    check_invalid([](auto& wc) { wc.max_world_objects = 16385U; });
    check_valid([](auto& wc) { wc.max_world_objects = 16384U; });
    check_invalid([](auto& wc) { wc.carcass_decay_rate = -0.1f; });
    check_invalid([](auto& wc) { wc.egg_incubation_ticks = 0U; });
    check_invalid([](auto& wc) { wc.tide_amplitude = -0.1f; });
    check_invalid([](auto& wc) { wc.tide_amplitude = 200.01f; });
    check_valid([](auto& wc) { wc.tide_amplitude = 200.0f; });
    check_invalid([](auto& wc) { wc.tide_period_ticks = 0ULL; });
}

void test_presets_determinism_biomes_normals_and_rivers() {
    std::array<uint32_t, cc::kBiomeTypeCount> global_biome_counts{};
    cc::ThreadPool pool4(4);
    cc::ThreadPool pool1(1);

    for (cc::MapPreset preset : kAllPresets) {
        cc::WorldConfig cfg{};
        cfg.world_width = 1024.0f;
        cfg.world_height = 1024.0f;
        cfg.grid_width = 64;
        cfg.grid_height = 64;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = preset;
        cfg.seed = 4242ULL;
        cfg.dt = 0.05f;

        cc::FieldGrid g_single;
        cc::FieldGrid g_repeat;
        cc::FieldGrid g_mt;
        g_single.init(cfg);
        g_repeat.init(cfg);
        g_mt.init(cfg);

        // Exact determinism right after init
        const uint64_t init_hash = hash_grid(g_single);
        CC_CHECK_EQ(hash_grid(g_repeat), init_hash);
        CC_CHECK_EQ(hash_grid(g_mt), init_hash);

        // Different seed must diverge
        cc::WorldConfig diff_cfg = cfg;
        diff_cfg.seed += 17ULL;
        cc::FieldGrid g_diff;
        g_diff.init(diff_cfg);
        CC_CHECK(hash_grid(g_diff) != init_hash);

        // Erosion droplets must visibly shape terrain compared to 0 droplets
        cc::WorldConfig no_erode = cfg;
        no_erode.erosion_droplets = 0U;
        cc::FieldGrid g_raw;
        g_raw.init(no_erode);
        CC_CHECK(hash_grid(g_raw) != init_hash);

        // Step with 1 thread vs 4 threads -> bitwise identical state hash
        for (uint64_t t = 0; t < 25; ++t) {
            g_single.step(t, cfg.dt, nullptr);
            g_repeat.step(t, cfg.dt, &pool1);
            g_mt.step(t, cfg.dt, &pool4);
        }
        const uint64_t h1 = hash_grid(g_single);
        CC_CHECK_EQ(hash_grid(g_repeat), h1);
        CC_CHECK_EQ(hash_grid(g_mt), h1);

        // Inspect biomes, slopes, normals, and river flow directionality
        std::array<uint32_t, cc::kBiomeTypeCount> biome_counts{};
        uint32_t underwater_cells = 0;
        uint32_t terrestrial_cells = 0;
        float max_slope = 0.0f;
        float min_slope = 1.0f;
        uint32_t river_checked = 0;
        uint32_t river_downhill = 0;
        const float sea_z = g_single.sea_level_z();

        for (uint32_t i = 0; i < g_single.cell_count(); ++i) {
            const uint8_t b = g_single.biome()[i];
            CC_CHECK(b < cc::kBiomeTypeCount);
            ++biome_counts[b];
            ++global_biome_counts[b];

            const float z = g_single.elevation()[i];
            CC_CHECK(std::isfinite(z) && z >= 0.0f && z <= cfg.terrain_height_scale + 1e-4f);

            const float nx = g_single.normal_x()[i];
            const float ny = g_single.normal_y()[i];
            const float nz = g_single.normal_z()[i];
            const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
            CC_CHECK_NEAR(nlen, 1.0f, 1e-4f);
            CC_CHECK(nz > 0.0f);

            const float sl = g_single.slope()[i];
            CC_CHECK(sl >= 0.0f && sl <= 1.0f);
            max_slope = std::max(max_slope, sl);
            min_slope = std::min(min_slope, sl);

            const float m = g_single.moisture()[i];
            CC_CHECK(m >= 0.0f && m <= 1.0f);

            if (z < sea_z) {
                ++underwater_cells;
                CC_CHECK(b == static_cast<uint8_t>(cc::BiomeType::DeepSea) ||
                         b == static_cast<uint8_t>(cc::BiomeType::ShallowsReef));
                CC_CHECK_NEAR(m, 1.0f, 1e-5f);
            } else {
                ++terrestrial_cells;
                CC_CHECK(b >= static_cast<uint8_t>(cc::BiomeType::BeachMarsh));
                if (g_single.river_flux()[i] > 0.08f && sl > 0.02f) {
                    const float vx = g_single.flow_vx()[i];
                    const float vy = g_single.flow_vy()[i];
                    const float spd = std::hypot(vx, vy);
                    if (spd > 1e-4f) {
                        ++river_checked;
                        // Verify true physical elevation descent along river flow direction
                        // (both infinitesimal s -> 0+ and uniform world-space probe_step).
                        if (flow_descends_strictly(
                                g_single,
                                i % g_single.width(),
                                i / g_single.width(),
                                vx / spd,
                                vy / spd)) {
                            ++river_downhill;
                        }
                    }
                }
            }
        }

        // Every preset must contain both underwater and terrestrial habitats with realistic relief.
        CC_CHECK(underwater_cells > 50U);
        CC_CHECK(terrestrial_cells > 50U);
        CC_CHECK(max_slope > 0.12f);
        CC_CHECK(min_slope < 0.08f);

        // Count distinct biomes present in this preset
        uint32_t distinct_biomes = 0;
        for (uint32_t c : biome_counts) {
            if (c > 0U) ++distinct_biomes;
        }
        CC_CHECK(distinct_biomes >= 4U);

        // Rivers on sloped land must flow strictly downhill!
        CC_CHECK(river_checked > 5U);
        CC_CHECK_EQ(river_downhill, river_checked);

        // Verify bilinear samplers consistency at an interior point
        const float sx = 412.5f;
        const float sy = 587.25f;
        const float h_val = g_single.sample_height(sx, sy);
        const float d_val = g_single.sample_water_depth(sx, sy);
        CC_CHECK_NEAR(d_val, sea_z - h_val, 1e-4f);
        const cc::Vec3 n_val = g_single.sample_normal(sx, sy);
        CC_CHECK_NEAR(n_val.length(), 1.0f, 1e-4f);
        CC_CHECK(n_val.z > 0.0f);
        const float m_val = g_single.sample_moisture(sx, sy);
        CC_CHECK(m_val >= 0.0f && m_val <= 1.0f);
    }

    // Across all 5 presets, all 7 Whittaker/amphibious biomes must be represented!
    for (size_t b = 0; b < global_biome_counts.size(); ++b) {
        CC_CHECK(global_biome_counts[b] > 0U);
    }

    // Verify natural outer framing (Archipelago framed by ocean; AlpineLakes framed by mountain rim)
    {
        cc::WorldConfig cfg{};
        cfg.grid_width = 48;
        cfg.grid_height = 48;
        cfg.map_preset = cc::MapPreset::Archipelago;
        cc::FieldGrid arch;
        arch.init(cfg);
        uint32_t border_water = 0;
        uint32_t border_total = 0;
        for (uint32_t x = 0; x < arch.width(); ++x) {
            for (uint32_t y : {0U, arch.height() - 1U}) {
                ++border_total;
                if (arch.elevation()[y * arch.width() + x] < arch.sea_level_z()) ++border_water;
            }
        }
        CC_CHECK(border_water > (border_total * 8U) / 10U);

        cfg.map_preset = cc::MapPreset::AlpineLakes;
        cc::FieldGrid alpine;
        alpine.init(cfg);
        uint32_t border_land = 0;
        for (uint32_t x = 0; x < alpine.width(); ++x) {
            for (uint32_t y : {0U, alpine.height() - 1U}) {
                if (alpine.elevation()[y * alpine.width() + x] > alpine.sea_level_z()) ++border_land;
            }
        }
        CC_CHECK(border_land > (border_total * 8U) / 10U);
    }
}

void test_matter_conservation_and_biome_ecology(cc::Topology topology, cc::MapPreset preset) {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.topology = topology;
    cfg.map_preset = preset;
    cfg.seed = 2026ULL;
    cfg.nutrient_diffusion = 0.18f;
    cfg.nutrient_advection = 0.40f;
    cfg.detritus_advection = 0.35f;
    cfg.plant_growth_rate = 0.25f;
    cfg.detritus_decay_rate = 0.15f;
    cfg.dt = 0.05f;

    cc::FieldGrid grid;
    grid.init(cfg);

    // Seed uneven nutrient hotspots and detritus piles across land, coastlines, and underwater cells.
    uint32_t seeded_land = 0;
    uint32_t seeded_sea = 0;
    for (uint32_t y = 0; y < grid.height(); ++y) {
        for (uint32_t x = 0; x < grid.width(); ++x) {
            const uint32_t idx = y * grid.width() + x;
            if ((x + y) % 5 == 0) {
                grid.detritus_mut()[idx] += 3.5f;
                grid.dissolved_nutrient_mut()[idx] += 2.0f;
                if (grid.elevation()[idx] >= grid.sea_level_z()) {
                    ++seeded_land;
                } else {
                    ++seeded_sea;
                }
            }
        }
    }
    CC_CHECK(seeded_land > 10U);
    CC_CHECK(seeded_sea > 10U);

    const cc::MatterSummary before = grid.compute_matter_summary();
    CC_CHECK(before.total() > 0.0);

    cc::ThreadPool pool(4);
    for (uint64_t t = 0; t < 250; ++t) {
        grid.step(t, cfg.dt, &pool);
    }

    const cc::MatterSummary after = grid.compute_matter_summary();

    // Detritus decayed into dissolved nutrients and plants grew across biomes.
    CC_CHECK(after.detritus < before.detritus * 0.5);
    CC_CHECK(after.plant_biomass > before.plant_biomass);

    // Exact total matter conservation across land, coastline, rivers, and sea!
    const double rel_err = std::abs(after.total() - before.total()) / before.total();
    CC_CHECK(rel_err < 1e-5);

    // Strict non-negativity and finiteness everywhere.
    for (uint32_t i = 0; i < grid.cell_count(); ++i) {
        CC_CHECK(std::isfinite(grid.dissolved_nutrient()[i]) && grid.dissolved_nutrient()[i] >= 0.0f);
        CC_CHECK(std::isfinite(grid.plant_biomass()[i]) && grid.plant_biomass()[i] >= 0.0f);
        CC_CHECK(std::isfinite(grid.detritus()[i]) && grid.detritus()[i] >= 0.0f);
    }
}

void test_matter_conservation_and_biome_growth_rates() {
    test_matter_conservation_and_biome_ecology(cc::Topology::Bounded, cc::MapPreset::Archipelago);
    test_matter_conservation_and_biome_ecology(cc::Topology::Bounded, cc::MapPreset::RiverDelta);
    test_matter_conservation_and_biome_ecology(cc::Topology::Bounded, cc::MapPreset::CanyonOasis);
    test_matter_conservation_and_biome_ecology(cc::Topology::Toroidal, cc::MapPreset::Archipelago);

    // Verify biome-driven plant growth: sunlit ShallowsReef outperforms dark DeepSea,
    // and moist Forest/Meadow outperforms arid Desert under equal starting nutrient/plant stocks!
    cc::WorldConfig cfg{};
    cfg.world_width = 768.0f;
    cfg.world_height = 768.0f;
    cfg.grid_width = 48;
    cfg.grid_height = 48;
    cfg.map_preset = cc::MapPreset::CanyonOasis;
    cfg.seed = 777ULL;
    cfg.nutrient_diffusion = 0.0f;
    cfg.nutrient_advection = 0.0f;
    cfg.detritus_advection = 0.0f;
    cfg.plant_growth_rate = 0.40f;
    cfg.dt = 0.05f;

    cc::FieldGrid grid;
    grid.init(cfg);

    for (uint32_t i = 0; i < grid.cell_count(); ++i) {
        grid.dissolved_nutrient_mut()[i] = 2.0f;
        grid.plant_biomass_mut()[i] = 0.1f;
        grid.detritus_mut()[i] = 0.0f;
    }

    // Step at summer midday (high sunlight) so biome ecology differences are clear.
    for (uint64_t t = 0; t < 160; ++t) {
        grid.step(cfg.season_length_ticks / 4ULL + cfg.day_length_ticks / 4ULL, cfg.dt);
    }

    double sum_reef = 0.0, sum_deep = 0.0, sum_lush = 0.0, sum_desert = 0.0;
    uint32_t cnt_reef = 0, cnt_deep = 0, cnt_lush = 0, cnt_desert = 0;
    for (uint32_t i = 0; i < grid.cell_count(); ++i) {
        const auto b = static_cast<cc::BiomeType>(grid.biome()[i]);
        const double p = static_cast<double>(grid.plant_biomass()[i]);
        if (b == cc::BiomeType::ShallowsReef) { sum_reef += p; ++cnt_reef; }
        else if (b == cc::BiomeType::DeepSea) { sum_deep += p; ++cnt_deep; }
        else if (b == cc::BiomeType::Forest || b == cc::BiomeType::Meadow) { sum_lush += p; ++cnt_lush; }
        else if (b == cc::BiomeType::Desert) { sum_desert += p; ++cnt_desert; }
    }
    CC_CHECK(cnt_reef > 0U && cnt_deep > 0U && cnt_lush > 0U && cnt_desert > 0U);
    CC_CHECK((sum_reef / cnt_reef) > (sum_deep / cnt_deep) * 1.4);
    CC_CHECK((sum_lush / cnt_lush) > (sum_desert / cnt_desert) * 1.4);

    // Verify rivers conservatively advect dissolved nutrients & detritus downhill toward deltas/seas!
    {
        cc::WorldConfig rcfg{};
        rcfg.world_width = 768.0f;
        rcfg.world_height = 768.0f;
        rcfg.grid_width = 48;
        rcfg.grid_height = 48;
        rcfg.topology = cc::Topology::Bounded;
        rcfg.map_preset = cc::MapPreset::RiverDelta;
        rcfg.seed = 9090ULL;
        rcfg.initial_dissolved_nutrient = 0.0f;
        rcfg.initial_plant_biomass = 0.0f;
        rcfg.nutrient_diffusion = 0.0f;
        rcfg.plant_growth_rate = 0.0f;
        rcfg.detritus_decay_rate = 0.0f;
        rcfg.nutrient_advection = 0.50f;
        rcfg.detritus_advection = 0.50f;
        rcfg.current_strength = 24.0f;
        rcfg.dt = 0.05f;

        cc::FieldGrid rgrid;
        rgrid.init(rcfg);

        // Seed nutrient + detritus pulse on highland river cells (above sea level with active river_flux).
        uint32_t seeded_river = 0;
        for (uint32_t i = 0; i < rgrid.cell_count(); ++i) {
            if (rgrid.elevation()[i] > rgrid.sea_level_z() + 10.0f && rgrid.river_flux()[i] > 0.12f) {
                rgrid.dissolved_nutrient_mut()[i] = 5.0f;
                rgrid.detritus_mut()[i] = 5.0f;
                ++seeded_river;
            }
        }
        CC_CHECK(seeded_river > 5U);

        auto mean_elev = [&](const std::vector<float>& f) {
            double num = 0.0, den = 0.0;
            for (uint32_t i = 0; i < rgrid.cell_count(); ++i) {
                num += static_cast<double>(f[i]) * static_cast<double>(rgrid.elevation()[i]);
                den += static_cast<double>(f[i]);
            }
            return den > 0.0 ? (num / den) : 0.0;
        };

        const cc::MatterSummary before = rgrid.compute_matter_summary();
        const double nutr_z0 = mean_elev(rgrid.dissolved_nutrient());
        const double detr_z0 = mean_elev(rgrid.detritus());

        cc::ThreadPool pool(4);
        for (uint64_t t = 0; t < 120; ++t) {
            rgrid.step(t, rcfg.dt, &pool);
        }

        const cc::MatterSummary after = rgrid.compute_matter_summary();
        const double nutr_z1 = mean_elev(rgrid.dissolved_nutrient());
        const double detr_z1 = mean_elev(rgrid.detritus());

        // Mean elevation of both nutrients and detritus moved strictly downhill!
        CC_CHECK(nutr_z1 < nutr_z0 - 1.5);
        CC_CHECK(detr_z1 < detr_z0 - 1.5);

        // Exact independent conservation of dissolved nutrient and detritus!
        CC_CHECK(std::abs(after.dissolved_nutrient - before.dissolved_nutrient) / before.dissolved_nutrient < 1e-5);
        CC_CHECK(std::abs(after.detritus - before.detritus) / before.detritus < 1e-5);
    }
}

void test_live_terrain_sculpt_brush() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.topology = cc::Topology::Bounded;
    cfg.map_preset = cc::MapPreset::Archipelago;
    cfg.seed = 1337ULL;
    cfg.dt = 0.05f;

    cc::FieldGrid grid;
    grid.init(cfg);

    // Find an underwater cell and a terrestrial cell.
    float sea_wx = -1.0f, sea_wy = -1.0f;
    float land_wx = -1.0f, land_wy = -1.0f;
    for (uint32_t y = 4; y < grid.height() - 4; ++y) {
        for (uint32_t x = 4; x < grid.width() - 4; ++x) {
            const uint32_t idx = y * grid.width() + x;
            const float wx = (static_cast<float>(x) + 0.5f) * grid.cell_width();
            const float wy = (static_cast<float>(y) + 0.5f) * grid.cell_height();
            if (sea_wx < 0.0f && grid.biome()[idx] == static_cast<uint8_t>(cc::BiomeType::DeepSea)) {
                sea_wx = wx;
                sea_wy = wy;
            }
            if (land_wx < 0.0f && grid.elevation()[idx] > grid.sea_level_z() + 25.0f) {
                land_wx = wx;
                land_wy = wy;
            }
        }
    }
    CC_CHECK(sea_wx >= 0.0f && land_wx >= 0.0f);

    const cc::MatterSummary matter0 = grid.compute_matter_summary();

    // 1. Raise a DeepSea location cleanly above sea level -> island emerges!
    const float h_sea_before = grid.sample_height(sea_wx, sea_wy);
    const float depth_sea_before = grid.sample_water_depth(sea_wx, sea_wy);
    const float temp_sea_before = grid.sample_temperature(sea_wx, sea_wy);
    CC_CHECK(depth_sea_before > 0.0f);
    // Lowering DeepSea further underwater must cool it (matching piecewise underwater depth cooling).
    CC_CHECK(grid.apply_terrain_sculpt_brush(sea_wx, sea_wy, 48.0f, -15.0f) > 0U);
    if (grid.sample_height(sea_wx, sea_wy) < h_sea_before - 1.0f) {
        CC_CHECK(grid.sample_temperature(sea_wx, sea_wy) < temp_sea_before);
    }
    // Restoring elevation restores temperature cleanly.
    CC_CHECK(grid.apply_terrain_sculpt_brush(sea_wx, sea_wy, 48.0f, 15.0f) > 0U);
    if (std::abs(grid.sample_height(sea_wx, sea_wy) - h_sea_before) < 1e-3f) {
        CC_CHECK_NEAR(grid.sample_temperature(sea_wx, sea_wy), temp_sea_before, 0.05f);
    }
    const uint32_t raised = grid.apply_terrain_sculpt_brush(sea_wx, sea_wy, 64.0f, 110.0f);
    CC_CHECK(raised > 0U);

    const float h_sea_after = grid.sample_height(sea_wx, sea_wy);
    const float depth_sea_after = grid.sample_water_depth(sea_wx, sea_wy);
    const cc::BiomeType b_sea_after = grid.sample_biome(sea_wx, sea_wy);
    CC_CHECK(h_sea_after > h_sea_before + 50.0f);
    CC_CHECK(depth_sea_after < 0.0f);
    CC_CHECK(static_cast<uint8_t>(b_sea_after) >= static_cast<uint8_t>(cc::BiomeType::BeachMarsh));

    // Exact matter conservation across raising terrain, plus updated unit normals!
    const cc::MatterSummary matter1 = grid.compute_matter_summary();
    CC_CHECK_NEAR(matter1.total(), matter0.total(), 1e-6);
    const cc::Vec3 n_sculpt = grid.sample_normal(sea_wx + grid.cell_width(), sea_wy);
    CC_CHECK_NEAR(n_sculpt.length(), 1.0f, 1e-4f);
    CC_CHECK(n_sculpt.z > 0.0f);
    CC_CHECK(grid.sample_slope(sea_wx + grid.cell_width(), sea_wy) > 0.05f);

    // 2. Lower a high land peak below sea level -> lagoon/basin forms!
    const float h_land_before = grid.sample_height(land_wx, land_wy);
    CC_CHECK(grid.sample_water_depth(land_wx, land_wy) < 0.0f);
    const uint32_t lowered = grid.apply_terrain_sculpt_brush(land_wx, land_wy, 64.0f, -130.0f);
    CC_CHECK(lowered > 0U);

    const float h_land_after = grid.sample_height(land_wx, land_wy);
    const float depth_land_after = grid.sample_water_depth(land_wx, land_wy);
    const cc::BiomeType b_land_after = grid.sample_biome(land_wx, land_wy);
    CC_CHECK(h_land_after < h_land_before - 40.0f);
    CC_CHECK(depth_land_after > 0.0f);
    CC_CHECK(b_land_after == cc::BiomeType::DeepSea || b_land_after == cc::BiomeType::ShallowsReef);
    CC_CHECK_NEAR(grid.sample_moisture(land_wx, land_wy), 1.0f, 1e-4f);

    // Exact matter conservation across lowering terrain AND subsequent stepping!
    const cc::MatterSummary matter2 = grid.compute_matter_summary();
    CC_CHECK_NEAR(matter2.total(), matter0.total(), 1e-6);

    cc::ThreadPool pool(4);
    for (uint64_t t = 0; t < 60; ++t) {
        grid.step(t, cfg.dt, &pool);
    }
    const cc::MatterSummary matter3 = grid.compute_matter_summary();
    CC_CHECK(std::abs(matter3.total() - matter0.total()) / matter0.total() < 1e-5);

    // 3. Temperature brush & live config climate updates refresh Alpine biomes cleanly.
    {
        float warm_wx = -1.0f, warm_wy = -1.0f;
        for (uint32_t y = 2; y < grid.height() - 2 && warm_wx < 0.0f; ++y) {
            for (uint32_t x = 2; x < grid.width() - 2 && warm_wx < 0.0f; ++x) {
                const uint32_t idx = y * grid.width() + x;
                const auto b = static_cast<cc::BiomeType>(grid.biome()[idx]);
                if (b == cc::BiomeType::Meadow || b == cc::BiomeType::Forest || b == cc::BiomeType::BeachMarsh) {
                    warm_wx = (static_cast<float>(x) + 0.5f) * grid.cell_width();
                    warm_wy = (static_cast<float>(y) + 0.5f) * grid.cell_height();
                }
            }
        }
        CC_CHECK(warm_wx >= 0.0f);
        const uint32_t cooled = grid.apply_temperature_brush(warm_wx, warm_wy, 48.0f, -40.0f);
        CC_CHECK(cooled > 0U);
        CC_CHECK(grid.sample_biome(warm_wx, warm_wy) == cc::BiomeType::Alpine);
        cc::WorldConfig warm_cfg = cfg;
        warm_cfg.base_temperature = 65.0f; // +45 degC shift thaws the cooled cell back above 4.5 degC
        grid.sync_live_config(warm_cfg, 60);
        CC_CHECK(grid.sample_temperature(warm_wx, warm_wy) > 10.0f);
        CC_CHECK(grid.sample_biome(warm_wx, warm_wy) != cc::BiomeType::Alpine);
    }

    // 4. Invalid inputs safely ignored without poisoning grid state.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CC_CHECK_EQ(grid.apply_terrain_sculpt_brush(sea_wx, sea_wy, 40.0f, nan), 0U);
    CC_CHECK_EQ(grid.apply_terrain_sculpt_brush(sea_wx, sea_wy, 40.0f, inf), 0U);
    CC_CHECK_EQ(grid.apply_terrain_sculpt_brush(sea_wx, sea_wy, -10.0f, 20.0f), 0U);
    CC_CHECK_EQ(grid.apply_terrain_sculpt_brush(sea_wx, sea_wy, 40.0f, 0.0f), 0U);
    CC_CHECK(std::isfinite(grid.compute_matter_summary().total()));
}

void test_cycles_open_ocean_curl_and_pheromones() {
    // Open ocean (sea_level = 1.0, Toroidal) verifies divergence-free curl flow on rectangular grids.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 640.0f;
        cfg.world_height = 320.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.topology = cc::Topology::Toroidal;
        cfg.sea_level = 1.0f;
        cfg.day_length_ticks = 100;
        cfg.season_length_ticks = 400;
        cfg.current_strength = 20.0f;

        cc::FieldGrid grid;
        grid.init(cfg);

        const int w = static_cast<int>(grid.width());
        const int h = static_cast<int>(grid.height());
        const double inv_2dx = 0.5 / static_cast<double>(grid.cell_width());
        const double inv_2dy = 0.5 / static_cast<double>(grid.cell_height());
        double max_div = 0.0;
        double max_spd = 0.0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const double du_dx = (static_cast<double>(grid.flow_vx()[grid.index_of(x + 1, y)]) -
                                      static_cast<double>(grid.flow_vx()[grid.index_of(x - 1, y)])) * inv_2dx;
                const double dv_dy = (static_cast<double>(grid.flow_vy()[grid.index_of(x, y + 1)]) -
                                      static_cast<double>(grid.flow_vy()[grid.index_of(x, y - 1)])) * inv_2dy;
                max_div = std::max(max_div, std::abs(du_dx + dv_dy));

                const uint32_t idx = grid.index_of(x, y);
                max_spd = std::max(max_spd, static_cast<double>(std::hypot(grid.flow_vx()[idx], grid.flow_vy()[idx])));
            }
        }
        CC_CHECK_NEAR(max_spd, 20.0, 1e-3);
        CC_CHECK(max_div < 1e-4);

        // Verify day/night & season cycles oscillate properly.
        grid.step(25, 0.05f);
        const float sun_day = grid.cycle_state().global_sunlight;
        grid.step(75, 0.05f);
        const float sun_night = grid.cycle_state().global_sunlight;
        CC_CHECK(sun_day > 0.6f);
        CC_CHECK_NEAR(sun_night, 0.02f, 1e-4f);

        grid.step(100, 0.05f);
        const float temp_summer = grid.cycle_state().global_temp_offset;
        grid.step(300, 0.05f);
        const float temp_winter = grid.cycle_state().global_temp_offset;
        CC_CHECK(temp_summer > temp_winter + 10.0f);
    }

    // All-land boundary case (sea_level = 0.0) and minimal 4x4 grid stay finite and conserve matter.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 256.0f;
        cfg.world_height = 256.0f;
        cfg.grid_width = 16;
        cfg.grid_height = 16;
        cfg.sea_level = 0.0f;
        cc::FieldGrid dry_grid;
        dry_grid.init(cfg);
        const double m0 = dry_grid.compute_matter_summary().total();
        for (uint64_t t = 0; t < 20; ++t) {
            dry_grid.step(t, 0.05f);
        }
        const double m1 = dry_grid.compute_matter_summary().total();
        CC_CHECK(std::isfinite(m1));
        CC_CHECK(std::abs(m1 - m0) / std::max(m0, 1e-6) < 1e-5);

        // Minimal 4x4 grid across all 5 presets (boundary test for erosion/normals/rivers).
        for (cc::MapPreset preset : kAllPresets) {
            cc::WorldConfig tiny{};
            tiny.world_width = 64.0f;
            tiny.world_height = 64.0f;
            tiny.grid_width = 4;
            tiny.grid_height = 4;
            tiny.map_preset = preset;
            cc::FieldGrid tg;
            tg.init(tiny);
            tg.step(0, 0.05f);
            CC_CHECK(std::isfinite(tg.compute_matter_summary().total()));
            CC_CHECK_NEAR(tg.sample_normal(32.0f, 32.0f).length(), 1.0f, 1e-4f);
        }

        // Non-square aspect ratios (both isotropic and anisotropic cells) & extreme sea_level/scale
        struct AspectCase { float ww, wh; uint32_t gw, gh; float sl, hs; };
        const std::array<AspectCase, 4> edge_cases = {{
            {2048.0f, 512.0f, 64, 16, 0.42f, 160.0f},
            {2048.0f, 512.0f, 32, 32, 0.42f, 160.0f},
            {512.0f, 512.0f, 24, 24, 0.01f, 5.0f},
            {512.0f, 512.0f, 24, 24, 0.99f, 1000.0f},
        }};
        for (const auto& ec : edge_cases) {
            cc::WorldConfig ecfg{};
            ecfg.world_width = ec.ww;
            ecfg.world_height = ec.wh;
            ecfg.grid_width = ec.gw;
            ecfg.grid_height = ec.gh;
            ecfg.sea_level = ec.sl;
            ecfg.terrain_height_scale = ec.hs;
            ecfg.map_preset = cc::MapPreset::RiverDelta;
            cc::FieldGrid eg;
            eg.init(ecfg);
            const double em0 = eg.compute_matter_summary().total();
            for (uint64_t t = 0; t < 15; ++t) {
                eg.step(t, 0.05f);
            }
            const double em1 = eg.compute_matter_summary().total();
            CC_CHECK(std::isfinite(em1));
            CC_CHECK(std::abs(em1 - em0) / std::max(em0, 1e-6) < 1e-5);
            CC_CHECK_NEAR(eg.sample_normal(ec.ww * 0.5f, ec.wh * 0.5f).length(), 1.0f, 1e-4f);
        }

        // Uninitialized FieldGrid safe defaults.
        cc::FieldGrid empty_grid;
        CC_CHECK_EQ(empty_grid.sample_height(10.0f, 10.0f), 0.0f);
        CC_CHECK_EQ(empty_grid.sample_water_depth(10.0f, 10.0f), 0.0f);
        CC_CHECK_EQ(empty_grid.sample_normal(10.0f, 10.0f).z, 1.0f);
        CC_CHECK_EQ(empty_grid.apply_terrain_sculpt_brush(10.0f, 10.0f, 10.0f, 5.0f), 0U);
        empty_grid.step(0, 0.05f);
    }

    // Pheromone diffusion, toroidal seam wrap, decay, gradient, and NaN/Inf guards.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 320.0f;
        cfg.world_height = 320.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.topology = cc::Topology::Toroidal;
        cfg.dt = 0.05f;

        cc::FieldGrid grid;
        grid.init(cfg);

        grid.emit_pheromone(0, 5.0f, 165.0f, 10.0f);
        const float peak_before = grid.sample_pheromone(0, 5.0f, 165.0f);
        CC_CHECK(peak_before > 9.0f);

        for (uint64_t t = 0; t < 20; ++t) {
            grid.step(t, cfg.dt);
        }

        const float peak_after = grid.sample_pheromone(0, 5.0f, 165.0f);
        const float wrapped_nb = grid.sample_pheromone(0, 315.0f, 165.0f);
        CC_CHECK(peak_after < peak_before);
        CC_CHECK(wrapped_nb > 0.01f);

        const cc::Vec2 grad = grid.sample_pheromone_gradient(0, 20.0f, 165.0f);
        CC_CHECK(grad.x < -1e-4f);

        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        CC_CHECK_EQ(grid.graze_plant(16.0f, 16.0f, nan), 0.0f);
        CC_CHECK_EQ(grid.graze_plant(16.0f, 16.0f, inf), 0.0f);
        CC_CHECK(!grid.deposit_detritus(16.0f, 16.0f, nan));
        CC_CHECK(!grid.deposit_detritus(16.0f, 16.0f, inf));
        grid.emit_pheromone(0, 16.0f, 16.0f, nan);
        grid.emit_pheromone(0, 16.0f, 16.0f, inf);
        const double matter_before_bad_dt = grid.compute_matter_summary().total();
        const float phero_before_bad_dt = grid.sample_pheromone(0, 5.0f, 165.0f);
        grid.step(21, nan);
        grid.step(22, -0.5f);
        CC_CHECK_NEAR(grid.compute_matter_summary().total(), matter_before_bad_dt, 1e-6);
        CC_CHECK_NEAR(grid.sample_pheromone(0, 5.0f, 165.0f), phero_before_bad_dt, 1e-6f);
        CC_CHECK(std::isfinite(grid.compute_matter_summary().total()));
        CC_CHECK(std::isfinite(grid.sample_pheromone(0, 16.0f, 16.0f)));
    }
}

void test_anisotropic_grid_rivers_and_moisture() {
    // 1. Anisotropic grids (both cell_w > cell_h and cell_w < cell_h, including extreme 64:1
    //    ratios at high elevation scale and both Bounded & Toroidal seam wrapping) must route
    //    terrestrial rivers and runoff strictly downhill along the true world-space direction.
    struct AnisoCase {
        float world_w;
        float world_h;
        uint32_t grid_w;
        uint32_t grid_h;
        cc::Topology topology;
        cc::MapPreset preset;
        float height_scale;
    };
    const std::array<AnisoCase, 15> cases = {{
        {2048.0f,  512.0f, 48, 48, cc::Topology::Bounded,  cc::MapPreset::RiverDelta,    160.0f},
        { 512.0f, 2048.0f, 48, 48, cc::Topology::Bounded,  cc::MapPreset::RiverDelta,    160.0f},
        {2048.0f,  512.0f, 48, 48, cc::Topology::Bounded,  cc::MapPreset::Archipelago,   160.0f},
        { 512.0f, 2048.0f, 48, 48, cc::Topology::Bounded,  cc::MapPreset::Archipelago,   160.0f},
        {2048.0f,  512.0f, 48, 48, cc::Topology::Bounded,  cc::MapPreset::VolcanicAtoll, 160.0f},
        { 512.0f, 2048.0f, 48, 48, cc::Topology::Bounded,  cc::MapPreset::AlpineLakes,   160.0f},
        {2048.0f,  512.0f, 48, 48, cc::Topology::Bounded,  cc::MapPreset::CanyonOasis,   160.0f},
        {2560.0f,  320.0f, 40, 40, cc::Topology::Bounded,  cc::MapPreset::RiverDelta,    160.0f},
        { 320.0f, 2560.0f, 40, 40, cc::Topology::Bounded,  cc::MapPreset::RiverDelta,    160.0f},
        {2048.0f,  512.0f, 48, 48, cc::Topology::Toroidal, cc::MapPreset::RiverDelta,    160.0f},
        { 512.0f, 2048.0f, 48, 48, cc::Topology::Toroidal, cc::MapPreset::RiverDelta,    160.0f},
        {4096.0f,   64.0f, 48, 48, cc::Topology::Bounded,  cc::MapPreset::RiverDelta,   1000.0f},
        {  64.0f, 4096.0f, 48, 48, cc::Topology::Bounded,  cc::MapPreset::RiverDelta,   1000.0f},
        {4096.0f,   64.0f, 48, 48, cc::Topology::Toroidal, cc::MapPreset::RiverDelta,   1000.0f},
        {  64.0f, 4096.0f, 48, 48, cc::Topology::Toroidal, cc::MapPreset::RiverDelta,   1000.0f},
    }};

    for (size_t c = 0; c < cases.size(); ++c) {
        const auto& ac = cases[c];
        cc::WorldConfig cfg{};
        cfg.world_width = ac.world_w;
        cfg.world_height = ac.world_h;
        cfg.grid_width = ac.grid_w;
        cfg.grid_height = ac.grid_h;
        cfg.topology = ac.topology;
        cfg.map_preset = ac.preset;
        cfg.terrain_height_scale = ac.height_scale;
        cfg.seed = 6100ULL + static_cast<uint64_t>(c) * 31ULL;

        cc::FieldGrid grid;
        grid.init(cfg);
        CC_CHECK(std::abs(grid.cell_width() - grid.cell_height()) > 1.0f);

        const float sea_z = grid.sea_level_z();
        uint32_t river_checked = 0;
        uint32_t river_downhill = 0;
        uint32_t land_flow_checked = 0;
        uint32_t land_flow_downhill = 0;

        for (uint32_t i = 0; i < grid.cell_count(); ++i) {
            const float z = grid.elevation()[i];
            if (z < sea_z) {
                continue;
            }
            const float vx = grid.flow_vx()[i];
            const float vy = grid.flow_vy()[i];
            const float spd = std::hypot(vx, vy);
            if (spd <= 1e-4f) {
                continue;
            }
            const bool descends = flow_descends_strictly(
                grid, i % grid.width(), i / grid.width(), vx / spd, vy / spd
            );
            ++land_flow_checked;
            if (descends) {
                ++land_flow_downhill;
            }
            if (grid.river_flux()[i] > 0.08f && grid.slope()[i] > 0.02f) {
                ++river_checked;
                if (descends) {
                    ++river_downhill;
                }
            }
        }

        CC_CHECK(river_checked > 5U);
        CC_CHECK_EQ(river_downhill, river_checked);
        CC_CHECK(land_flow_checked > 50U);
        CC_CHECK_EQ(land_flow_downhill, land_flow_checked);
    }

    // 1b. Targeted anisotropic ridge/diagonal-valley case (cell_w = 64, cell_h = 16):
    //     Center (3,3)=50, East (4,3)=48, South (3,4)=80, SE (4,4)=25, others=80.
    //     Probing with (ux * 0.5*cell_w, uy * 0.5*cell_h) would falsely accept the SE direction
    //     even though moving along (ux, uy) in world space climbs the South wall (52.6 > 50).
    //     True uniform world-space probing must reject SE and route strictly downhill East (+X).
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 128.0f;
        cfg.grid_width = 8;
        cfg.grid_height = 8;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = cc::MapPreset::Archipelago;
        cfg.sea_level = 0.2f;
        cfg.terrain_height_scale = 80.0f;
        cfg.erosion_droplets = 0U;
        cfg.current_strength = 20.0f;
        cfg.seed = 4444ULL;

        cc::FieldGrid grid;
        grid.init(cfg);
        // Flatten all cells to 80.0f.
        grid.apply_terrain_sculpt_brush(256.0f, 64.0f, 512.0f, 500.0f);
        const float single_r = 0.5f * std::min(grid.cell_width(), grid.cell_height());
        auto cell_center = [&](uint32_t gx, uint32_t gy) -> cc::Vec2 {
            return {
                (static_cast<float>(gx) + 0.5f) * grid.cell_width(),
                (static_cast<float>(gy) + 0.5f) * grid.cell_height()
            };
        };
        const cc::Vec2 c33 = cell_center(3, 3);
        const cc::Vec2 c43 = cell_center(4, 3);
        const cc::Vec2 c44 = cell_center(4, 4);
        CC_CHECK_EQ(grid.apply_terrain_sculpt_brush(c33.x, c33.y, single_r, -30.0f), 1U); // 50
        CC_CHECK_EQ(grid.apply_terrain_sculpt_brush(c43.x, c43.y, single_r, -32.0f), 1U); // 48
        CC_CHECK_EQ(grid.apply_terrain_sculpt_brush(c44.x, c44.y, single_r, -55.0f), 1U); // 25

        const size_t idx33 = 3U * grid.width() + 3U;
        CC_CHECK_NEAR(grid.elevation()[idx33], 50.0f, 1e-4f);
        const float vx = grid.flow_vx()[idx33];
        const float vy = grid.flow_vy()[idx33];
        const float spd = std::hypot(vx, vy);
        CC_CHECK(spd > 1e-3f);
        CC_CHECK(vx > 0.0f);
        CC_CHECK_NEAR(vy, 0.0f, 1e-5f);
        CC_CHECK(flow_descends_strictly(grid, 3U, 3U, vx / spd, vy / spd));
    }

    // 1c. Bilinear saddle quad case:
    //     Center (3,3)=50, East (4,3)=54, South (3,4)=54, SE (4,4)=10, West (2,3)=46, others=80.
    //     Heading SE dips below 50 by probe_step (46.8 < 50) yet climbs uphill over a ridge for
    //     small steps (50.33 > 50 at 0.25*probe_step). Strict descent must reject SE and route West.
    //     When West is raised back to 80 (pure saddle bowl), flow must zero out rather than climb.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 128.0f;
        cfg.world_height = 128.0f;
        cfg.grid_width = 8;
        cfg.grid_height = 8;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = cc::MapPreset::Archipelago;
        cfg.sea_level = 0.05f;
        cfg.terrain_height_scale = 80.0f;
        cfg.erosion_droplets = 0U;
        cfg.current_strength = 20.0f;
        cfg.seed = 4445ULL;

        cc::FieldGrid grid;
        grid.init(cfg);
        grid.apply_terrain_sculpt_brush(64.0f, 64.0f, 128.0f, 500.0f); // All 80
        const float single_r = 0.5f * std::min(grid.cell_width(), grid.cell_height());
        auto sculpt_cell = [&](uint32_t gx, uint32_t gy, float target_z) {
            const float cx = (static_cast<float>(gx) + 0.5f) * grid.cell_width();
            const float cy = (static_cast<float>(gy) + 0.5f) * grid.cell_height();
            const float cur = grid.elevation()[static_cast<size_t>(gy) * grid.width() + gx];
            CC_CHECK_EQ(grid.apply_terrain_sculpt_brush(cx, cy, single_r, target_z - cur), 1U);
        };
        sculpt_cell(3, 3, 50.0f);
        sculpt_cell(4, 3, 54.0f);
        sculpt_cell(3, 4, 54.0f);
        sculpt_cell(4, 4, 10.0f);
        sculpt_cell(2, 3, 46.0f);

        const size_t idx33 = 3U * grid.width() + 3U;
        const float vx = grid.flow_vx()[idx33];
        const float vy = grid.flow_vy()[idx33];
        const float spd = std::hypot(vx, vy);
        CC_CHECK(spd > 1e-3f);
        CC_CHECK(vx < 0.0f);
        CC_CHECK_NEAR(vy, 0.0f, 1e-5f);
        CC_CHECK(flow_descends_strictly(grid, 3U, 3U, vx / spd, vy / spd));

        // Pure bilinear saddle bowl (all 4 axial neighbors > 50, only diagonal SE = 10): must not climb!
        sculpt_cell(2, 3, 80.0f);
        CC_CHECK_NEAR(grid.flow_vx()[idx33], 0.0f, 1e-6f);
        CC_CHECK_NEAR(grid.flow_vy()[idx33], 0.0f, 1e-6f);

        // 1d. Blocked steepest diagonal (NE=10 behind N=60, E=60) + unblocked valid diagonal
        //     (SW=20 behind W=49, S=49): fallback must select the unblocked SW diagonal rather
        //     than skipping it for a shallow axial neighbor.
        grid.apply_terrain_sculpt_brush(64.0f, 64.0f, 128.0f, 500.0f); // All 80
        sculpt_cell(3, 3, 50.0f);
        sculpt_cell(3, 2, 60.0f);
        sculpt_cell(4, 3, 60.0f);
        sculpt_cell(4, 2, 10.0f);
        sculpt_cell(2, 3, 49.0f);
        sculpt_cell(3, 4, 49.0f);
        sculpt_cell(2, 4, 20.0f);

        const float vx2 = grid.flow_vx()[idx33];
        const float vy2 = grid.flow_vy()[idx33];
        const float spd2 = std::hypot(vx2, vy2);
        CC_CHECK(spd2 > 1e-3f);
        CC_CHECK(vx2 < -1e-3f);
        CC_CHECK(vy2 > 1e-3f);
        CC_CHECK(flow_descends_strictly(grid, 3U, 3U, vx2 / spd2, vy2 / spd2));
    }

    // 2. Water-proximity moisture decay_len must treat cell_w and cell_h symmetrically on
    //    coarse anisotropic grids (cell_h >> 0.14 * min_world vs cell_w >> 0.14 * min_world).
    auto measure_single_coarse_step_moisture_boost = [](
        float world_w, float world_h, uint32_t grid_w, uint32_t grid_h,
        uint32_t water_x, uint32_t water_y, uint32_t probe_x, uint32_t probe_y
    ) -> float {
        cc::WorldConfig cfg{};
        cfg.world_width = world_w;
        cfg.world_height = world_h;
        cfg.grid_width = grid_w;
        cfg.grid_height = grid_h;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = cc::MapPreset::CanyonOasis;
        cfg.sea_level = 0.5f;
        cfg.terrain_height_scale = 100.0f;
        cfg.erosion_droplets = 0U;
        cfg.seed = 8080ULL;

        cc::FieldGrid grid;
        grid.init(cfg);

        // Flatten entire world cleanly above sea level (elevation == 100 everywhere).
        grid.apply_terrain_sculpt_brush(world_w * 0.5f, world_h * 0.5f, std::max(world_w, world_h), 500.0f);
        const size_t probe_idx = static_cast<size_t>(probe_y) * grid.width() + static_cast<size_t>(probe_x);
        const float dry_moisture = grid.moisture()[probe_idx];

        // Carve exactly one cell below sea level using half of the smaller cell dimension as radius.
        const float wx = (static_cast<float>(water_x) + 0.5f) * grid.cell_width();
        const float wy = (static_cast<float>(water_y) + 0.5f) * grid.cell_height();
        const float single_cell_r = 0.5f * std::min(grid.cell_width(), grid.cell_height());
        const uint32_t carved = grid.apply_terrain_sculpt_brush(wx, wy, single_cell_r, -100.0f);
        CC_CHECK_EQ(carved, 1U);
        CC_CHECK(grid.elevation()[static_cast<size_t>(water_y) * grid.width() + water_x] < grid.sea_level_z());
        CC_CHECK(grid.elevation()[probe_idx] >= grid.sea_level_z());

        return grid.moisture()[probe_idx] - dry_moisture;
    };

    // Grid A: cell_w = 16, cell_h = 128; 0.14 * min(256, 1024) = 35.84 < cell_h.
    // Probe one cell north of (8, 4) -> dist_water == cell_h == 128 == decay_len.
    const float boost_tall_cells = measure_single_coarse_step_moisture_boost(
        256.0f, 1024.0f, 16, 8, 8, 4, 8, 3
    );
    // Grid B: cell_w = 128, cell_h = 16; 0.14 * min(1024, 256) = 35.84 < cell_w.
    // Probe one cell west of (4, 8) -> dist_water == cell_w == 128 == decay_len (same upwind orographic).
    const float boost_wide_cells = measure_single_coarse_step_moisture_boost(
        1024.0f, 256.0f, 8, 16, 4, 8, 3, 8
    );

    const float expected_boost = 0.38f * (std::exp(-1.0f) - std::exp(-10.0f));
    CC_CHECK_NEAR(boost_tall_cells, expected_boost, 1e-4f);
    CC_CHECK_NEAR(boost_wide_cells, expected_boost, 1e-4f);
    CC_CHECK_NEAR(boost_tall_cells, boost_wide_cells, 1e-5f);
}

void test_milestone_c_tides_and_shelter_cover() {
    // 1. Dynamic Intertidal Tidal Cycle (high tide floods beach, low tide exposes reef, dry world stays 0).
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.map_preset = cc::MapPreset::Archipelago;
        cfg.seed = 202601ULL;
        cfg.sea_level = 0.42f;
        cfg.terrain_height_scale = 80.0f;
        cfg.tide_amplitude = 3.0f;
        cfg.tide_period_ticks = 400ULL;
        cfg.dt = 1.0f / 60.0f;

        cc::FieldGrid grid;
        grid.init(cfg);

        const float base_sea = grid.sea_level_z();
        CC_CHECK_NEAR(base_sea, cfg.sea_level * cfg.terrain_height_scale, 1e-4f);
        CC_CHECK_NEAR(grid.effective_sea_level_z(), base_sea, 1e-5f);
        CC_CHECK_NEAR(grid.effective_sea_level_z(0ULL), base_sea, 1e-5f);

        // Quarter period -> high tide (+tide_amplitude).
        grid.update_cycle_only(100ULL);
        CC_CHECK_NEAR(grid.effective_sea_level_z(), base_sea + 3.0f, 1e-3f);
        CC_CHECK_NEAR(grid.effective_sea_level_z(100ULL), grid.effective_sea_level_z(), 1e-5f);
        CC_CHECK_NEAR(grid.cycle_state().tide_phase, 0.25f, 1e-5f);
        CC_CHECK_NEAR(grid.cycle_state().tide_offset_z, 3.0f, 1e-3f);
        // Mean sea level datum stays constant.
        CC_CHECK_NEAR(grid.sea_level_z(), base_sea, 1e-5f);

        // Find a coastal cell whose elevation sits in the intertidal zone (base_sea < h < base_sea + 3.0).
        bool found_intertidal = false;
        for (uint32_t y = 0; y < grid.height() && !found_intertidal; ++y) {
            for (uint32_t x = 0; x < grid.width() && !found_intertidal; ++x) {
                const float wx = (static_cast<float>(x) + 0.5f) * grid.cell_width();
                const float wy = (static_cast<float>(y) + 0.5f) * grid.cell_height();
                const float h = grid.sample_height(wx, wy);
                if (h > base_sea + 0.3f && h < base_sea + 2.7f) {
                    found_intertidal = true;
                    // Flooded at high tide!
                    CC_CHECK(grid.sample_effective_water_depth(wx, wy) > 0.0f);
                    // Dry at mean tide and low tide!
                    CC_CHECK(grid.sample_water_depth(wx, wy) < 0.0f);
                    grid.update_cycle_only(300ULL);
                    CC_CHECK_NEAR(grid.effective_sea_level_z(), base_sea - 3.0f, 1e-3f);
                    CC_CHECK(grid.sample_effective_water_depth(wx, wy) < -3.0f);
                }
            }
        }
        CC_CHECK(found_intertidal);

        // Full period wraps back to base sea level.
        grid.update_cycle_only(400ULL);
        CC_CHECK_NEAR(grid.effective_sea_level_z(), base_sea, 1e-3f);

        // Dry world guard: sea_level == 0 must NEVER flood even when tide_amplitude > 0.
        cc::WorldConfig dry_cfg = cfg;
        dry_cfg.sea_level = 0.0f;
        dry_cfg.terrain_height_scale = 2.0f;
        dry_cfg.tide_amplitude = 5.0f;
        CC_CHECK(!dry_cfg.validate().has_value());
        cc::FieldGrid dry_grid;
        dry_grid.init(dry_cfg);
        dry_grid.update_cycle_only(100ULL);
        CC_CHECK_NEAR(dry_grid.effective_sea_level_z(), 0.0f, 1e-6f);
        CC_CHECK_NEAR(dry_grid.cycle_state().tide_offset_z, 0.0f, 1e-6f);
    }

    // 2. Canopy & Rock Ledge Shelter Cover (`sample_shelter`).
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.map_preset = cc::MapPreset::RiverDelta;
        cfg.seed = 314159ULL;
        cfg.sea_level = 0.35f;
        cfg.terrain_height_scale = 80.0f;

        cc::FieldGrid grid;
        grid.init(cfg);

        float max_forest_shelter = 0.0f;
        float min_deep_sea_shelter = 1.0f;
        bool found_forest = false;
        bool found_deep_sea = false;
        for (uint32_t y = 0; y < grid.height(); ++y) {
            for (uint32_t x = 0; x < grid.width(); ++x) {
                const size_t idx = static_cast<size_t>(y) * grid.width() + x;
                const float wx = (static_cast<float>(x) + 0.5f) * grid.cell_width();
                const float wy = (static_cast<float>(y) + 0.5f) * grid.cell_height();
                const float sh = grid.sample_shelter(wx, wy);
                CC_CHECK(std::isfinite(sh) && sh >= 0.0f && sh <= 1.0f);
                const auto b = static_cast<cc::BiomeType>(grid.biome()[idx]);
                if (b == cc::BiomeType::Forest) {
                    found_forest = true;
                    max_forest_shelter = std::max(max_forest_shelter, sh);
                } else if (b == cc::BiomeType::DeepSea && grid.rock_mask()[idx] == 0U) {
                    found_deep_sea = true;
                    min_deep_sea_shelter = std::min(min_deep_sea_shelter, sh);
                }
            }
        }
        CC_CHECK(found_forest);
        CC_CHECK(found_deep_sea);
        CC_CHECK(max_forest_shelter >= 0.45f);
        CC_CHECK(min_deep_sea_shelter <= 0.15f);

        // Sculpt a sheer rock/cliff wall on a flat dry arena and verify adjacent rock-ledge shelter rises.
        cc::WorldConfig flat{};
        flat.world_width = 256.0f;
        flat.world_height = 256.0f;
        flat.grid_width = 16;
        flat.grid_height = 16;
        flat.topology = cc::Topology::Bounded;
        flat.sea_level = 0.0f;
        flat.terrain_height_scale = 80.0f;
        flat.erosion_droplets = 0;
        flat.rock_threshold = 2.0f;
        flat.initial_plant_biomass = 0.0f;
        cc::FieldGrid fgrid;
        fgrid.init(flat);

        const float open_sh = fgrid.sample_shelter(120.0f, 120.0f);
        // Raise a steep cliff peak immediately adjacent to (120, 120).
        fgrid.apply_terrain_sculpt_brush(136.0f, 120.0f, 12.0f, 70.0f);
        const float cliff_sh = fgrid.sample_shelter(120.0f, 120.0f);
        CC_CHECK(cliff_sh > open_sh + 0.10f);
    }
}

void test_biome_targets_and_weather_fronts() {
    cc::ThreadPool pool4(4);
    std::array<uint32_t, cc::kBiomeTypeCount> total_seen{};

    // 1. Every BiomeTarget (Diverse + all 11 specific biomes) must generate deterministically
    //    and make its requested biome strongly represented (>= 25% of cells) when specified.
    for (uint8_t bt_u = 0U; bt_u <= static_cast<uint8_t>(cc::BiomeTarget::Volcanic); ++bt_u) {
        cc::WorldConfig cfg{};
        cfg.world_width = 2048.0f;
        cfg.world_height = 2048.0f;
        cfg.grid_width = 64;
        cfg.grid_height = 64;
        cfg.map_preset = cc::MapPreset::Continent;
        cfg.biome_target = static_cast<cc::BiomeTarget>(bt_u);
        cfg.seed = 7777ULL;
        cfg.erosion_droplets = 600U;
        CC_CHECK(!cfg.validate().has_value());

        cc::FieldGrid g1;
        cc::FieldGrid g4;
        g1.init(cfg, nullptr);
        g4.init(cfg, &pool4);
        CC_CHECK_EQ(hash_grid(g1), hash_grid(g4));

        std::array<uint32_t, cc::kBiomeTypeCount> counts{};
        for (uint8_t b : g1.biome()) {
            CC_CHECK(b < cc::kBiomeTypeCount);
            ++counts[b];
            ++total_seen[b];
        }
        if (bt_u > 0U) {
            const uint32_t target_idx = static_cast<uint32_t>(bt_u - 1U);
            const float frac = static_cast<float>(counts[target_idx]) / static_cast<float>(g1.cell_count());
            CC_CHECK(frac >= 0.25f);
        }
    }
    for (uint32_t b = 0U; b < cc::kBiomeTypeCount; ++b) {
        CC_CHECK(total_seen[b] > 0U);
    }

    // 2. Dynamic moving weather fronts & pinned modes: determinism, wind/fog/precip physics & exact matter conservation.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 1024.0f;
        cfg.world_height = 1024.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.map_preset = cc::MapPreset::Continent;
        cfg.seed = 1337ULL;
        cfg.dt = 1.0f / 60.0f;
        cfg.enable_weather = true;
        cfg.weather_mode = cc::WeatherMode::Dynamic;
        cfg.weather_intensity = 1.5f;

        cc::FieldGrid g1;
        cc::FieldGrid g4;
        g1.init(cfg, nullptr);
        g4.init(cfg, &pool4);
        const double matter0 = g1.compute_matter_summary().total();

        bool saw_active_front = false;
        for (uint64_t t = 1; t <= 420; ++t) {
            g1.step(t, cfg.dt, nullptr);
            g4.step(t, cfg.dt, &pool4);
            for (const auto& f : g1.weather_state().fronts) {
                if (f.active != 0U) saw_active_front = true;
            }
        }
        CC_CHECK(saw_active_front);
        CC_CHECK_EQ(hash_grid(g1), hash_grid(g4));
        const double matter1 = g1.compute_matter_summary().total();
        CC_CHECK_NEAR(matter1, matter0, 1e-2);
    }

    // 3. Pinned modes immediately affect weather samples, vision attenuation, and preserve matter conservation.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.seed = 909ULL;
        cfg.enable_weather = true;
        cfg.weather_intensity = 1.2f;

        cfg.weather_mode = cc::WeatherMode::PinnedOvercastFog;
        cc::FieldGrid fog_g;
        fog_g.init(cfg);
        const float fog_vis = fog_g.sample_vision_weather_scale(256.0f, 256.0f, 0.0f);
        CC_CHECK(fog_vis < 0.80f);

        cfg.weather_mode = cc::WeatherMode::PinnedClear;
        cc::FieldGrid clear_g;
        clear_g.init(cfg);
        const float clear_vis = clear_g.sample_vision_weather_scale(256.0f, 256.0f, 0.0f);
        CC_CHECK(clear_vis > 0.95f);

        cfg.weather_mode = cc::WeatherMode::PinnedSnowStorm;
        cc::FieldGrid snow_g;
        snow_g.init(cfg);
        const double snow_m0 = snow_g.compute_matter_summary().total();
        for (uint64_t t = 1; t <= 40; ++t) {
            snow_g.step(t, cfg.dt, nullptr);
        }
        const auto sw = snow_g.sample_weather(256.0f, 256.0f);
        CC_CHECK(sw.precip > 0.40f);
        CC_CHECK(sw.snow_frac > 0.50f);
        CC_CHECK(sw.wind.length() > 5.0f);
        CC_CHECK_NEAR(snow_g.compute_matter_summary().total(), snow_m0, 1e-2);
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_3d_math_and_config_validation);
    CC_RUN_TEST(test_presets_determinism_biomes_normals_and_rivers);
    CC_RUN_TEST(test_matter_conservation_and_biome_growth_rates);
    CC_RUN_TEST(test_live_terrain_sculpt_brush);
    CC_RUN_TEST(test_cycles_open_ocean_curl_and_pheromones);
    CC_RUN_TEST(test_anisotropic_grid_rivers_and_moisture);
    CC_RUN_TEST(test_milestone_c_tides_and_shelter_cover);
    CC_RUN_TEST(test_biome_targets_and_weather_fronts);
    return cc_test::summary("test_field_grid");
}
