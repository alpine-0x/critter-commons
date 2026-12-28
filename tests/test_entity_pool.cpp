#include "test_framework.hpp"

#include "cc/entity_pool.hpp"
#include "cc/rng.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

void test_spawn_lookup_despawn_and_stale_handles() {
    cc::EntityPool pool(8);
    CC_CHECK_EQ(pool.capacity(), 8U);
    CC_CHECK_EQ(pool.count(), 0U);
    CC_CHECK(pool.empty());

    cc::EntitySpawnDesc d1{};
    d1.x = 10.0f;
    d1.y = 20.0f;
    d1.z = 35.0f;
    d1.yaw = 0.5f;
    d1.pitch = 0.25f;
    d1.roll = -0.15f;
    d1.vz = 2.5f;
    d1.omega_yaw = 0.3f;
    d1.omega_pitch = -0.2f;
    d1.omega_roll = 0.1f;
    d1.gait_phase = 1.1f;
    d1.oxygen = 0.85f;
    d1.hydration = 0.72f;
    d1.energy = 12.5f;
    d1.species_id = 7;

    cc::EntitySpawnDesc d2{};
    d2.x = 30.0f;
    d2.y = 40.0f;
    d2.z = 75.5f;
    d2.yaw = -1.2f;
    d2.pitch = -0.4f;
    d2.roll = 0.6f;
    d2.vz = -4.0f;
    d2.omega_yaw = -0.7f;
    d2.omega_pitch = 0.45f;
    d2.omega_roll = -0.35f;
    d2.gait_phase = -0.9f;
    d2.oxygen = 0.42f;
    d2.hydration = 0.33f;
    d2.energy = 8.0f;
    d2.species_id = 9;

    const cc::EntityHandle h1 = pool.spawn(d1);
    const cc::EntityHandle h2 = pool.spawn(d2);

    CC_CHECK(h1.is_valid());
    CC_CHECK(h2.is_valid());
    CC_CHECK_EQ(pool.count(), 2U);
    CC_CHECK(pool.is_alive(h1));
    CC_CHECK(pool.is_alive(h2));

    const uint32_t idx1 = pool.resolve_dense(h1);
    const uint32_t idx2 = pool.resolve_dense(h2);
    CC_CHECK_EQ(idx1, 0U);
    CC_CHECK_EQ(idx2, 1U);
    CC_CHECK_EQ(pool.x[idx1], 10.0f);
    CC_CHECK_EQ(pool.z[idx1], 35.0f);
    CC_CHECK_NEAR(pool.pitch[idx1], 0.25f, 1e-6f);
    CC_CHECK_NEAR(pool.oxygen[idx1], 0.85f, 1e-6f);
    CC_CHECK_NEAR(pool.hydration[idx1], 0.72f, 1e-6f);

    // Populate 3D forces/torques & limb contact on idx2 to verify swap-and-pop copies EVERY 3D SoA field.
    pool.limb_contact_frac[idx2] = 0.65f;
    pool.force_z[idx2] = 14.5f;
    pool.torque_pitch[idx2] = -3.2f;
    pool.torque_roll[idx2] = 2.1f;

    // Despawn first entity -> second swaps into dense index 0.
    CC_CHECK(pool.despawn(h1));
    CC_CHECK(!pool.despawn(h1));
    CC_CHECK(!pool.is_alive(h1));
    CC_CHECK(pool.is_alive(h2));
    CC_CHECK_EQ(pool.count(), 1U);

    const uint32_t new_idx2 = pool.resolve_dense(h2);
    CC_CHECK_EQ(new_idx2, 0U);
    CC_CHECK_EQ(pool.x[new_idx2], 30.0f);
    CC_CHECK_EQ(pool.y[new_idx2], 40.0f);
    CC_CHECK_EQ(pool.z[new_idx2], 75.5f);
    CC_CHECK_NEAR(pool.yaw[new_idx2], -1.2f, 1e-6f);
    CC_CHECK_NEAR(pool.pitch[new_idx2], -0.4f, 1e-6f);
    CC_CHECK_NEAR(pool.roll[new_idx2], 0.6f, 1e-6f);
    CC_CHECK_NEAR(pool.vz[new_idx2], -4.0f, 1e-6f);
    CC_CHECK_NEAR(pool.omega_yaw[new_idx2], -0.7f, 1e-6f);
    CC_CHECK_NEAR(pool.omega_pitch[new_idx2], 0.45f, 1e-6f);
    CC_CHECK_NEAR(pool.omega_roll[new_idx2], -0.35f, 1e-6f);
    CC_CHECK_NEAR(pool.gait_phase[new_idx2], -0.9f, 1e-6f);
    CC_CHECK_NEAR(pool.oxygen[new_idx2], 0.42f, 1e-6f);
    CC_CHECK_NEAR(pool.hydration[new_idx2], 0.33f, 1e-6f);
    CC_CHECK_NEAR(pool.limb_contact_frac[new_idx2], 0.65f, 1e-6f);
    CC_CHECK_NEAR(pool.force_z[new_idx2], 14.5f, 1e-6f);
    CC_CHECK_NEAR(pool.torque_pitch[new_idx2], -3.2f, 1e-6f);
    CC_CHECK_NEAR(pool.torque_roll[new_idx2], 2.1f, 1e-6f);
    CC_CHECK_EQ(pool.species_id[new_idx2], 9U);
    CC_CHECK(pool.handle_at(0) == h2);

    // Respawning reuses freed slot with bumped generation; old handle stays stale!
    const cc::EntityHandle h3 = pool.spawn(d1);
    CC_CHECK(h3.is_valid());
    CC_CHECK_EQ(h3.slot, h1.slot);
    CC_CHECK(h3.generation != h1.generation);
    CC_CHECK(!pool.is_alive(h1));
    CC_CHECK(pool.is_alive(h3));
}

void test_capacity_exhaustion_and_clear() {
    cc::EntityPool pool(4);
    std::vector<cc::EntityHandle> handles;

    for (int i = 0; i < 4; ++i) {
        cc::EntitySpawnDesc d{};
        d.x = static_cast<float>(i);
        d.z = static_cast<float>(i * 10);
        const auto h = pool.spawn(d);
        CC_CHECK(h.is_valid());
        handles.push_back(h);
    }

    CC_CHECK(pool.full());
    CC_CHECK(!pool.spawn(cc::EntitySpawnDesc{}).is_valid());
    CC_CHECK_EQ(pool.count(), 4U);

    pool.clear();
    CC_CHECK(pool.empty());
    for (const auto& h : handles) {
        CC_CHECK(!pool.is_alive(h));
    }

    for (int i = 0; i < 4; ++i) {
        CC_CHECK(pool.spawn(cc::EntitySpawnDesc{}).is_valid());
    }
    CC_CHECK_EQ(pool.count(), 4U);
}

void test_zero_reallocation_under_churn() {
    constexpr uint32_t kCap = 256;
    cc::EntityPool pool(kCap);

    const uint64_t* id_ptr = pool.id.data();
    const float* x_ptr = pool.x.data();
    const float* y_ptr = pool.y.data();
    const float* z_ptr = pool.z.data();
    const float* yaw_ptr = pool.yaw.data();
    const float* pitch_ptr = pool.pitch.data();
    const float* oxy_ptr = pool.oxygen.data();
    const float* fz_ptr = pool.force_z.data();
    const float* e_ptr = pool.energy.data();

    cc::Rng rng(4242ULL);
    std::vector<cc::EntityHandle> live;
    std::vector<float> expected_x;
    std::vector<float> expected_z;

    for (int step = 0; step < 5000; ++step) {
        const bool do_spawn = live.empty() || (live.size() < kCap && rng.chance(0.55f));
        if (do_spawn) {
            cc::EntitySpawnDesc d{};
            d.x = rng.uniform_f32(0.0f, 1000.0f);
            d.y = rng.uniform_f32(0.0f, 1000.0f);
            d.z = rng.uniform_f32(0.0f, 160.0f);
            const auto h = pool.spawn(d);
            CC_CHECK(h.is_valid());
            live.push_back(h);
            expected_x.push_back(d.x);
            expected_z.push_back(d.z);
        } else {
            const uint32_t pick = rng.range_u32(static_cast<uint32_t>(live.size()));
            const auto h = live[pick];
            CC_CHECK(pool.is_alive(h));
            const uint32_t dense = pool.resolve_dense(h);
            CC_CHECK_EQ(pool.x[dense], expected_x[pick]);
            CC_CHECK_EQ(pool.z[dense], expected_z[pick]);
            CC_CHECK(pool.despawn(h));
            CC_CHECK(!pool.is_alive(h));

            live[pick] = live.back();
            live.pop_back();
            expected_x[pick] = expected_x.back();
            expected_x.pop_back();
            expected_z[pick] = expected_z.back();
            expected_z.pop_back();
        }
        CC_CHECK_EQ(pool.count(), static_cast<uint32_t>(live.size()));
    }

    for (size_t i = 0; i < live.size(); ++i) {
        const uint32_t dense = pool.resolve_dense(live[i]);
        CC_CHECK(dense < pool.count());
        CC_CHECK_EQ(pool.x[dense], expected_x[i]);
        CC_CHECK_EQ(pool.z[dense], expected_z[i]);
        CC_CHECK(pool.handle_at(dense) == live[i]);
    }

    // Verify zero buffer reallocation happened across 2D and 3D SoA arrays.
    CC_CHECK_EQ(pool.id.data(), id_ptr);
    CC_CHECK_EQ(pool.x.data(), x_ptr);
    CC_CHECK_EQ(pool.y.data(), y_ptr);
    CC_CHECK_EQ(pool.z.data(), z_ptr);
    CC_CHECK_EQ(pool.yaw.data(), yaw_ptr);
    CC_CHECK_EQ(pool.pitch.data(), pitch_ptr);
    CC_CHECK_EQ(pool.oxygen.data(), oxy_ptr);
    CC_CHECK_EQ(pool.force_z.data(), fz_ptr);
    CC_CHECK_EQ(pool.energy.data(), e_ptr);
}

void test_nan_desc_sanitization() {
    cc::EntityPool pool(4);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    cc::EntitySpawnDesc bad{};
    bad.x = nan;
    bad.y = nan;
    bad.z = nan;
    bad.vx = nan;
    bad.vy = nan;
    bad.vz = nan;
    bad.yaw = nan;
    bad.pitch = nan;
    bad.roll = nan;
    bad.omega_yaw = nan;
    bad.omega_pitch = nan;
    bad.omega_roll = nan;
    bad.gait_phase = nan;
    bad.oxygen = nan;
    bad.hydration = nan;
    bad.radius = nan;
    bad.mass = nan;
    bad.inertia = nan;
    bad.drag = nan;
    bad.energy = nan;
    bad.max_energy = nan;
    bad.hp = nan;
    bad.max_hp = nan;
    bad.biomass = nan;
    bad.color_r = nan;

    const cc::EntityHandle h = pool.spawn(bad);
    CC_CHECK(h.is_valid());
    const uint32_t idx = pool.resolve_dense(h);
    CC_CHECK(std::isfinite(pool.x[idx]) && std::isfinite(pool.y[idx]) && std::isfinite(pool.z[idx]));
    CC_CHECK(std::isfinite(pool.yaw[idx]) && std::isfinite(pool.pitch[idx]) && std::isfinite(pool.roll[idx]));
    CC_CHECK(std::isfinite(pool.vz[idx]) && std::isfinite(pool.omega_yaw[idx]) &&
             std::isfinite(pool.omega_pitch[idx]) && std::isfinite(pool.omega_roll[idx]));
    CC_CHECK(std::isfinite(pool.gait_phase[idx]));
    CC_CHECK(std::isfinite(pool.oxygen[idx]) && pool.oxygen[idx] >= 0.0f && pool.oxygen[idx] <= 1.0f);
    CC_CHECK(std::isfinite(pool.hydration[idx]) && pool.hydration[idx] >= 0.0f && pool.hydration[idx] <= 1.0f);
    CC_CHECK(std::isfinite(pool.radius[idx]) && pool.radius[idx] > 0.0f);
    CC_CHECK(std::isfinite(pool.inv_mass[idx]) && pool.inv_mass[idx] > 0.0f);
    CC_CHECK(std::isfinite(pool.inv_inertia_3d[idx].x) && pool.inv_inertia_3d[idx].x > 0.0f);
    CC_CHECK(std::isfinite(pool.energy[idx]) && pool.energy[idx] >= 0.0f);
    CC_CHECK(std::isfinite(pool.biomass[idx]) && pool.biomass[idx] >= 0.0f);
    CC_CHECK(std::isfinite(pool.color_r[idx]) && pool.color_r[idx] >= 0.0f);
}

} // namespace

int main() {
    CC_RUN_TEST(test_spawn_lookup_despawn_and_stale_handles);
    CC_RUN_TEST(test_capacity_exhaustion_and_clear);
    CC_RUN_TEST(test_zero_reallocation_under_churn);
    CC_RUN_TEST(test_nan_desc_sanitization);
    return cc_test::summary("test_entity_pool");
}
