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

void test_find_dense_by_id_churn_and_rebuild_derived_caches() {
    // 1. Empty pool & ID == 0 edge cases.
    cc::EntityPool empty_pool(16);
    CC_CHECK_EQ(empty_pool.find_dense_by_id(0ULL), cc::EntityHandle::kInvalidSlot);
    CC_CHECK_EQ(empty_pool.find_dense_by_id(1ULL), cc::EntityHandle::kInvalidSlot);
    CC_CHECK_EQ(empty_pool.slot_at(0U), cc::EntityHandle::kInvalidSlot);

    // 2. Heavy spawn/despawn churn near capacity to exercise open-addressed id_hash_erase
    //    backward-shift deletion (both linear and cyclic wrap-around probe chains).
    constexpr uint32_t kCap = 32;
    cc::EntityPool pool(kCap);
    cc::Rng rng(918273ULL);

    std::vector<cc::EntityHandle> live_handles;
    std::vector<uint64_t> live_ids;
    std::vector<uint64_t> dead_ids;

    auto spawn_one = [&](uint32_t tag) {
        cc::EntitySpawnDesc d{};
        d.x = static_cast<float>(tag);
        d.use_blueprint = true;
        d.blueprint = cc::make_grazer_blueprint();
        d.traits.diet = 0.25f;
        d.traits.sociability = 0.65f;
        d.traits.dominance_drive = 0.45f;
        d.traits.pack_coordination = 0.55f;
        const cc::EntityHandle h = pool.spawn(d);
        CC_CHECK(h.is_valid());
        const uint32_t dense = pool.resolve_dense(h);
        CC_CHECK_EQ(pool.slot_at(dense), h.slot);
        live_handles.push_back(h);
        live_ids.push_back(pool.id[dense]);
    };

    // Fill to near full (30/32) so probe chains are dense in the 64-entry table.
    for (uint32_t i = 0; i < 30; ++i) {
        spawn_one(i);
    }

    for (int iter = 0; iter < 2500; ++iter) {
        // Alternate deleting from head, middle, and tail to force backward-shift chains and swap-and-pop.
        const bool should_despawn = (live_handles.size() >= 30U) || (!live_handles.empty() && rng.chance(0.50f));
        if (should_despawn) {
            const uint32_t pick = (iter % 3 == 0)
                ? 0U
                : rng.range_u32(static_cast<uint32_t>(live_handles.size()));
            const cc::EntityHandle h = live_handles[pick];
            const uint64_t eid = live_ids[pick];
            CC_CHECK_EQ(pool.find_dense_by_id(eid), pool.resolve_dense(h));
            CC_CHECK(pool.despawn(h));
            CC_CHECK_EQ(pool.find_dense_by_id(eid), cc::EntityHandle::kInvalidSlot);
            dead_ids.push_back(eid);
            if (dead_ids.size() > 64U) {
                dead_ids.erase(dead_ids.begin());
            }
            live_handles[pick] = live_handles.back();
            live_handles.pop_back();
            live_ids[pick] = live_ids.back();
            live_ids.pop_back();
        } else {
            spawn_one(static_cast<uint32_t>(iter + 100));
        }

        // Verify lookup invariant every 25 iterations across all live & recent dead IDs.
        if ((iter % 25) == 0) {
            CC_CHECK_EQ(pool.find_dense_by_id(0ULL), cc::EntityHandle::kInvalidSlot);
            CC_CHECK_EQ(pool.find_dense_by_id(pool.next_id()), cc::EntityHandle::kInvalidSlot);
            CC_CHECK_EQ(pool.slot_at(pool.count()), cc::EntityHandle::kInvalidSlot);
            for (size_t k = 0; k < live_handles.size(); ++k) {
                const uint32_t d_handle = pool.resolve_dense(live_handles[k]);
                const uint32_t d_id = pool.find_dense_by_id(live_ids[k]);
                CC_CHECK_EQ(d_id, d_handle);
                CC_CHECK_EQ(pool.id[d_id], live_ids[k]);
            }
            for (uint64_t stale_id : dead_ids) {
                CC_CHECK_EQ(pool.find_dense_by_id(stale_id), cc::EntityHandle::kInvalidSlot);
            }
        }
    }

    // 3. Test rebuild_derived_caches(): corrupt all derived SoA caches & verify exact restoration.
    CC_CHECK(pool.count() >= 4U);
    for (uint32_t i = 0; i < pool.count(); ++i) {
        pool.traits[i].diet = 0.82f;
        pool.traits[i].sociability = 0.77f;
        pool.traits[i].dominance_drive = 0.61f;
        pool.traits[i].pack_coordination = 0.44f;
        pool.traits[i].pattern_type = static_cast<uint8_t>(cc::SkinPatternType::WarningStripes);
        pool.traits[i].pattern_scale = 0.5f;
        pool.traits[i].pattern_contrast = 0.9f;
        pool.blueprint[i].segments[0].radius_y = 2.25f;
        pool.actuators[i].display = (i == 0U) ? 1.5f : 0.65f; // out-of-range clamped to 1.0f
        pool.actuators[i].color_glow = (i == 0U) ? std::numeric_limits<float>::quiet_NaN() : 0.35f;

        // Corrupt all derived caches.
        pool.organ_mask[i] = 0U;
        pool.core_rz_cached[i] = 0.0f;
        pool.diet_cached[i] = -99.0f;
        pool.sociability_cached[i] = -99.0f;
        pool.dom_drive_cached[i] = -99.0f;
        pool.pack_coord_cached[i] = -99.0f;
        pool.pattern_byte_cached[i] = 255U;
        pool.sim_lod_tier[i] = 2U;
        pool.display_cached[i] = -1.0f;
        pool.glow_cached[i] = -1.0f;
        pool.cached_prop_force_local[i] = {9.0f, 8.0f, 7.0f};
        pool.cached_prop_torque_local[i] = {1.0f, 2.0f, 3.0f};
        pool.cached_prop_burn[i] = 42.0f;
    }

    pool.rebuild_derived_caches();

    CC_CHECK_EQ(pool.find_dense_by_id(0ULL), cc::EntityHandle::kInvalidSlot);
    for (uint32_t i = 0; i < pool.count(); ++i) {
        CC_CHECK_EQ(pool.find_dense_by_id(pool.id[i]), i);
        CC_CHECK_EQ(pool.organ_mask[i], cc::EntityPool::pack_organ_mask(pool.body[i].type_counts));
        CC_CHECK_NEAR(pool.core_rz_cached[i], 2.25f, 1e-6f);
        CC_CHECK_NEAR(pool.diet_cached[i], 0.82f, 1e-6f);
        CC_CHECK_NEAR(pool.sociability_cached[i], 0.77f, 1e-6f);
        CC_CHECK_NEAR(pool.dom_drive_cached[i], 0.61f, 1e-6f);
        CC_CHECK_NEAR(pool.pack_coord_cached[i], 0.44f, 1e-6f);
        CC_CHECK_EQ(pool.pattern_byte_cached[i], cc::pack_skin_pattern_byte(pool.traits[i]));
        CC_CHECK_EQ(pool.sim_lod_tier[i], 0U);
        CC_CHECK_NEAR(pool.display_cached[i], (i == 0U) ? 1.0f : 0.65f, 1e-6f);
        CC_CHECK_NEAR(pool.glow_cached[i], (i == 0U) ? 0.0f : 0.35f, 1e-6f);
        CC_CHECK_EQ(pool.cached_prop_force_local[i].x, 0.0f);
        CC_CHECK_EQ(pool.cached_prop_force_local[i].y, 0.0f);
        CC_CHECK_EQ(pool.cached_prop_force_local[i].z, 0.0f);
        CC_CHECK_EQ(pool.cached_prop_torque_local[i].x, 0.0f);
        CC_CHECK_EQ(pool.cached_prop_burn[i], 0.0f);
    }
    for (uint64_t stale_id : dead_ids) {
        CC_CHECK_EQ(pool.find_dense_by_id(stale_id), cc::EntityHandle::kInvalidSlot);
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_spawn_lookup_despawn_and_stale_handles);
    CC_RUN_TEST(test_capacity_exhaustion_and_clear);
    CC_RUN_TEST(test_zero_reallocation_under_churn);
    CC_RUN_TEST(test_nan_desc_sanitization);
    CC_RUN_TEST(test_find_dense_by_id_churn_and_rebuild_derived_caches);
    return cc_test::summary("test_entity_pool");
}
