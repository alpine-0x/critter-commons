#include "test_framework.hpp"

#include "cc/acoustics.hpp"
#include "cc/world_effects.hpp"
#include "cc/world_objects.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

cc::WorldConfig make_test_cfg(cc::Topology topo = cc::Topology::Toroidal) {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.topology = topo;
    cfg.max_world_objects = 32;
    return cfg;
}

void test_acoustic_field_emit_capacity_clear_and_sanitization() {
    const cc::WorldConfig cfg = make_test_cfg(cc::Topology::Toroidal);
    cc::AcousticField field;
    field.init(cfg);

    CC_CHECK_EQ(field.count(), 0U);
    CC_CHECK_EQ(field.capacity(), cc::kMaxAcousticEvents);
    CC_CHECK(!field.is_grid_dirty());

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    // Non-finite position/intensity/radius must be rejected.
    cc::AcousticEvent bad{};
    bad.x = 100.0f;
    bad.y = 100.0f;
    bad.z = 10.0f;
    bad.intensity = 0.8f;
    bad.radius = 50.0f;

    { auto e = bad; e.x = nan; CC_CHECK(!field.emit(e)); }
    { auto e = bad; e.y = inf; CC_CHECK(!field.emit(e)); }
    { auto e = bad; e.z = -inf; CC_CHECK(!field.emit(e)); }
    { auto e = bad; e.intensity = nan; CC_CHECK(!field.emit(e)); }
    { auto e = bad; e.radius = inf; CC_CHECK(!field.emit(e)); }

    // Sub-threshold intensity (<= 1e-4) or radius (<= 1e-3) must be rejected.
    { auto e = bad; e.intensity = 1e-4f; CC_CHECK(!field.emit(e)); }
    { auto e = bad; e.intensity = -0.5f; CC_CHECK(!field.emit(e)); }
    { auto e = bad; e.radius = 1e-3f; CC_CHECK(!field.emit(e)); }
    { auto e = bad; e.radius = -10.0f; CC_CHECK(!field.emit(e)); }
    CC_CHECK_EQ(field.count(), 0U);

    // Invalid SoundKind, out-of-range pitch/intensity/radius, and is_underwater sanitization.
    cc::AcousticEvent dirty = bad;
    dirty.intensity = 9.0f;     // clamps to 1.5f
    dirty.radius = 9999.0f;     // clamps to 2000.0f
    dirty.pitch = nan;          // fallback 0.0f
    dirty.is_underwater = 7U;   // sanitized to 1U
    dirty.kind = static_cast<cc::SoundKind>(99U); // sanitized to Movement
    CC_CHECK(field.emit(dirty));
    CC_CHECK(field.is_grid_dirty());
    CC_CHECK_EQ(field.count(), 1U);
    const cc::AcousticEvent& stored = field.event_at(0U);
    CC_CHECK_NEAR(stored.intensity, 1.5f, 1e-6f);
    CC_CHECK_NEAR(stored.radius, 2000.0f, 1e-6f);
    CC_CHECK_EQ(stored.pitch, 0.0f);
    CC_CHECK_EQ(stored.is_underwater, 1U);
    CC_CHECK(stored.kind == cc::SoundKind::Movement);

    // clear() resets count and max_event_radius_ immediately so sense() hears nothing.
    field.rebuild_spatial_grid(cfg);
    CC_CHECK(!field.is_grid_dirty());
    const cc::AcousticSenseResult heard = field.sense(
        100.0f, 100.0f, 10.0f, 0.0f, true, 1ULL, 0U, 0U, 0U, 1.0f, cfg
    );
    CC_CHECK(heard.intensity > 0.9f);

    field.clear();
    CC_CHECK_EQ(field.count(), 0U);
    CC_CHECK(field.is_grid_dirty());
    const cc::AcousticSenseResult silent = field.sense(
        100.0f, 100.0f, 10.0f, 0.0f, true, 1ULL, 0U, 0U, 0U, 1.0f, cfg
    );
    CC_CHECK_EQ(silent.intensity, 0.0f);

    // Capacity exhaustion at kMaxAcousticEvents.
    for (uint32_t i = 0; i < cc::kMaxAcousticEvents; ++i) {
        cc::AcousticEvent ev = bad;
        ev.source_id = static_cast<uint64_t>(i + 1U);
        CC_CHECK(field.emit(ev));
    }
    CC_CHECK_EQ(field.count(), cc::kMaxAcousticEvents);
    CC_CHECK(!field.emit(bad));
    CC_CHECK_EQ(field.count(), cc::kMaxAcousticEvents);
}

void test_acoustic_field_sensing_tiebreak_medium_seam_and_kin() {
    const cc::WorldConfig cfg = make_test_cfg(cc::Topology::Toroidal);
    cc::AcousticField field;
    field.init(cfg);

    // 1. Self-filtering: source_id == listener_id ignored, but source_id == 0 is NEVER self-filtered.
    cc::AcousticEvent self_ev{};
    self_ev.x = 200.0f; self_ev.y = 200.0f; self_ev.z = 0.0f;
    self_ev.intensity = 1.0f; self_ev.radius = 60.0f;
    self_ev.source_id = 42ULL;
    CC_CHECK(field.emit(self_ev));

    cc::AcousticEvent zero_src = self_ev;
    zero_src.source_id = 0ULL;
    zero_src.intensity = 0.4f;
    zero_src.kind = cc::SoundKind::Alarm;
    CC_CHECK(field.emit(zero_src));

    field.rebuild_spatial_grid(cfg);
    // Listener 42 ignores its own event (intensity 1.0) and hears source_id == 0 (intensity 0.4).
    const auto s42 = field.sense(200.0f, 200.0f, 0.0f, 0.0f, false, 42ULL, 0U, 0U, 0U, 1.0f, cfg);
    CC_CHECK_NEAR(s42.intensity, 0.4f, 1e-5f);
    CC_CHECK(s42.kind == cc::SoundKind::Alarm);
    // Listener 0 ALSO hears source_id == 0 (zero source_id is not self-filtered), plus hears 42 (stronger).
    const auto s0 = field.sense(200.0f, 200.0f, 0.0f, 0.0f, false, 0ULL, 0U, 0U, 0U, 1.0f, cfg);
    CC_CHECK_NEAR(s0.intensity, 1.0f, 1e-5f);

    // 2. Deterministic tie-breaking: smaller source_id wins, then smaller e_idx.
    field.clear();
    cc::AcousticEvent tie_hi{};
    tie_hi.x = 120.0f; tie_hi.y = 100.0f; tie_hi.z = 0.0f;
    tie_hi.intensity = 0.8f; tie_hi.radius = 80.0f;
    tie_hi.source_id = 200ULL; tie_hi.pitch = 0.9f;
    cc::AcousticEvent tie_lo = tie_hi;
    tie_lo.source_id = 100ULL; tie_lo.pitch = 0.25f;
    // Emit larger source_id first -> smaller source_id MUST still win!
    CC_CHECK(field.emit(tie_hi));
    CC_CHECK(field.emit(tie_lo));
    field.rebuild_spatial_grid(cfg);
    const auto res_src = field.sense(100.0f, 100.0f, 0.0f, 0.0f, false, 999ULL, 0U, 0U, 0U, 1.0f, cfg);
    CC_CHECK_NEAR(res_src.pitch, 0.25f, 1e-6f);

    // Equal perceived intensity AND equal source_id -> smaller e_idx wins.
    field.clear();
    cc::AcousticEvent idx0 = tie_lo;
    idx0.pitch = 0.15f;
    cc::AcousticEvent idx1 = tie_lo;
    idx1.pitch = 0.85f;
    CC_CHECK(field.emit(idx0)); // e_idx = 0
    CC_CHECK(field.emit(idx1)); // e_idx = 1
    field.rebuild_spatial_grid(cfg);
    const auto res_idx = field.sense(100.0f, 100.0f, 0.0f, 0.0f, false, 999ULL, 0U, 0U, 0U, 1.0f, cfg);
    CC_CHECK_NEAR(res_idx.pitch, 0.15f, 1e-6f);

    // 3. Toroidal seam wrap distance & relative angle.
    field.clear();
    cc::AcousticEvent seam_ev{};
    seam_ev.x = 4.0f; seam_ev.y = 256.0f; seam_ev.z = 0.0f;
    seam_ev.intensity = 1.0f; seam_ev.radius = 40.0f;
    seam_ev.source_id = 7ULL;
    CC_CHECK(field.emit(seam_ev));
    field.rebuild_spatial_grid(cfg);
    // Listener at x = 508 (distance = 8 across seam in +X direction), yaw = 0 -> rel_ang == 0.
    const auto seam_fwd = field.sense(508.0f, 256.0f, 0.0f, 0.0f, false, 99ULL, 0U, 0U, 0U, 1.0f, cfg);
    CC_CHECK(seam_fwd.intensity > 0.5f);
    CC_CHECK_NEAR(seam_fwd.rel_ang, 0.0f, 1e-5f);
    // Facing +Y (yaw = +pi/2) -> +X sound is to our right (-pi/2 -> rel_ang = -0.5).
    const auto seam_right = field.sense(508.0f, 256.0f, 0.0f, 0.5f * cc::kPi, false, 99ULL, 0U, 0U, 0U, 1.0f, cfg);
    CC_CHECK_NEAR(seam_right.rel_ang, -0.5f, 1e-5f);

    // 4. Underwater 1.2x range bonus vs 0.35x cross-medium attenuation, plus range_mult clamping [0.1, 4.0].
    field.clear();
    cc::AcousticEvent uw_ev{};
    uw_ev.x = 100.0f; uw_ev.y = 100.0f; uw_ev.z = 0.0f;
    uw_ev.intensity = 1.0f; uw_ev.radius = 50.0f;
    uw_ev.is_underwater = 1U;
    uw_ev.source_id = 5ULL;
    CC_CHECK(field.emit(uw_ev));
    field.rebuild_spatial_grid(cfg);

    // At distance 55 (> 50, < 50 * 1.2 = 60): heard underwater, silent in air!
    const auto uw_far = field.sense(155.0f, 100.0f, 0.0f, 0.0f, true, 99ULL, 0U, 0U, 0U, 1.0f, cfg);
    const auto air_far = field.sense(155.0f, 100.0f, 0.0f, 0.0f, false, 99ULL, 0U, 0U, 0U, 1.0f, cfg);
    CC_CHECK(uw_far.intensity > 0.01f);
    CC_CHECK_EQ(air_far.intensity, 0.0f);

    // At distance 0: cross-medium listener in air gets 0.35x attenuation.
    const auto air_near = field.sense(100.0f, 100.0f, 0.0f, 0.0f, false, 99ULL, 0U, 0U, 0U, 1.0f, cfg);
    CC_CHECK_NEAR(air_near.intensity, 0.35f, 1e-5f);

    // range_mult clamping: 0.001 -> 0.1 (eff_r = 5 * 1.2 = 6.0), 100.0 -> 4.0 (eff_r = 200 * 1.2 = 240.0), NaN -> 1.0.
    const auto rm_min_out = field.sense(107.0f, 100.0f, 0.0f, 0.0f, true, 99ULL, 0U, 0U, 0U, 0.001f, cfg);
    const auto rm_min_in = field.sense(105.0f, 100.0f, 0.0f, 0.0f, true, 99ULL, 0U, 0U, 0U, 0.001f, cfg);
    CC_CHECK_EQ(rm_min_out.intensity, 0.0f);
    CC_CHECK(rm_min_in.intensity > 0.0f);

    const auto rm_max_in = field.sense(335.0f, 100.0f, 0.0f, 0.0f, true, 99ULL, 0U, 0U, 0U, 100.0f, cfg);
    const auto rm_max_out = field.sense(345.0f, 100.0f, 0.0f, 0.0f, true, 99ULL, 0U, 0U, 0U, 100.0f, cfg);
    CC_CHECK(rm_max_in.intensity > 0.0f);
    CC_CHECK_EQ(rm_max_out.intensity, 0.0f);

    const auto rm_nan = field.sense(155.0f, 100.0f, 0.0f, 0.0f, true, 99ULL, 0U, 0U, 0U,
                                    std::numeric_limits<float>::quiet_NaN(), cfg);
    CC_CHECK_NEAR(rm_nan.intensity, uw_far.intensity, 1e-6f);

    // 5. is_kin matching: zero IDs must NOT match as kin; non-zero group/family/species match.
    field.clear();
    cc::AcousticEvent kin_ev{};
    kin_ev.x = 100.0f; kin_ev.y = 100.0f; kin_ev.z = 0.0f;
    kin_ev.intensity = 1.0f; kin_ev.radius = 40.0f;
    kin_ev.source_id = 10ULL;
    kin_ev.species_id = 0U;
    kin_ev.group_id = 0U;
    kin_ev.family_id = 0U;
    CC_CHECK(field.emit(kin_ev));
    field.rebuild_spatial_grid(cfg);
    // All zeros on both sides -> NOT kin (-1.0f)!
    CC_CHECK_EQ(field.sense(100.0f, 100.0f, 0.0f, 0.0f, false, 99ULL, 0U, 0U, 0U, 1.0f, cfg).is_kin, -1.0f);

    field.clear();
    kin_ev.species_id = 5U; kin_ev.group_id = 12U; kin_ev.family_id = 33U;
    CC_CHECK(field.emit(kin_ev));
    field.rebuild_spatial_grid(cfg);
    CC_CHECK_EQ(field.sense(100.0f, 100.0f, 0.0f, 0.0f, false, 99ULL, 99U, 12U, 99U, 1.0f, cfg).is_kin, 1.0f);
    CC_CHECK_EQ(field.sense(100.0f, 100.0f, 0.0f, 0.0f, false, 99ULL, 99U, 99U, 33U, 1.0f, cfg).is_kin, 1.0f);
    CC_CHECK_EQ(field.sense(100.0f, 100.0f, 0.0f, 0.0f, false, 99ULL, 5U, 99U, 99U, 1.0f, cfg).is_kin, 1.0f);
    CC_CHECK_EQ(field.sense(100.0f, 100.0f, 0.0f, 0.0f, false, 99ULL, 6U, 13U, 34U, 1.0f, cfg).is_kin, -1.0f);

    cc::StateHasher h1, h2;
    field.hash_state(h1);
    field.clear();
    field.hash_state(h2);
    CC_CHECK(h1.finish() != h2.finish());
}

void test_world_effect_pool_reserve_ink_index_and_rays() {
    const cc::WorldConfig cfg = make_test_cfg(cc::Topology::Toroidal);
    cc::WorldEffectPool pool;
    pool.init(cc::kMaxWorldEffects);

    CC_CHECK_EQ(pool.capacity(), cc::kMaxWorldEffects);
    CC_CHECK(pool.empty());

    // 1. Invalid kind rejection & NaN/Inf sanitization.
    cc::WorldEffectDesc bad_kind{};
    bad_kind.kind = static_cast<cc::WorldEffectKind>(cc::kWorldEffectKindCount);
    CC_CHECK(!pool.spawn(bad_kind));

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    cc::WorldEffectDesc dirty{};
    dirty.kind = cc::WorldEffectKind::VenomGlobule;
    dirty.x = nan; dirty.y = inf; dirty.z = -inf;
    dirty.vx = nan; dirty.vy = inf; dirty.vz = -nan;
    dirty.radius = 0.01f;       // clamps to 0.2f
    dirty.max_radius = 9999.0f; // clamps to 512.0f
    dirty.color_r = -1.0f;
    dirty.color_g = 2.0f;
    dirty.color_b = nan;
    dirty.payload = inf;
    dirty.max_age_ticks = 0U;   // clamps to 1U
    CC_CHECK(pool.spawn(dirty));
    CC_CHECK_EQ(pool.x[0], 0.0f);
    CC_CHECK_EQ(pool.y[0], 0.0f);
    CC_CHECK_EQ(pool.z[0], 0.0f);
    CC_CHECK_EQ(pool.vx[0], 0.0f);
    CC_CHECK_NEAR(pool.radius[0], 0.2f, 1e-6f);
    CC_CHECK_NEAR(pool.max_radius[0], 512.0f, 1e-6f);
    CC_CHECK_EQ(pool.color_r[0], 0.0f);
    CC_CHECK_EQ(pool.color_g[0], 1.0f);
    CC_CHECK_NEAR(pool.color_b[0], 0.5f, 1e-6f);
    CC_CHECK_EQ(pool.payload[0], 0.0f);
    CC_CHECK_EQ(pool.max_age_ticks[0], 1U);
    pool.clear();

    // 2. kWorldEffectVisualReserve: blocks AcousticRing at capacity - 64 while allowing gameplay effects up to capacity.
    const uint32_t visual_limit = pool.capacity() - cc::kWorldEffectVisualReserve;
    for (uint32_t i = 0; i < visual_limit; ++i) {
        cc::WorldEffectDesc d{};
        d.kind = cc::WorldEffectKind::SilkProjectile;
        CC_CHECK(pool.spawn(d));
    }
    CC_CHECK_EQ(pool.count(), visual_limit);

    cc::WorldEffectDesc ring{};
    ring.kind = cc::WorldEffectKind::AcousticRing;
    CC_CHECK(!pool.spawn(ring));

    // Gameplay effects still fill remaining kWorldEffectVisualReserve slots.
    for (uint32_t i = visual_limit; i < pool.capacity(); ++i) {
        cc::WorldEffectDesc d{};
        d.kind = cc::WorldEffectKind::ElectricPulse;
        CC_CHECK(pool.spawn(d));
    }
    CC_CHECK_EQ(pool.count(), pool.capacity());
    CC_CHECK(!pool.spawn(ring));
    {
        cc::WorldEffectDesc extra{};
        extra.kind = cc::WorldEffectKind::InkCloud;
        CC_CHECK(!pool.spawn(extra));
    }

    // 3. Incremental ink_indices_ swap-and-pop maintenance across all despawn_dense cases.
    pool.clear();
    auto spawn_ink = [&](float x, float y, float z, float r) {
        cc::WorldEffectDesc d{};
        d.kind = cc::WorldEffectKind::InkCloud;
        d.x = x; d.y = y; d.z = z; d.radius = r; d.max_radius = r;
        CC_CHECK(pool.spawn(d));
    };
    auto spawn_bolt = [&](float x) {
        cc::WorldEffectDesc d{};
        d.kind = cc::WorldEffectKind::SilkProjectile;
        d.x = x; d.y = 256.0f; d.z = 10.0f;
        CC_CHECK(pool.spawn(d));
    };

    // Layout: [0]=InkA, [1]=Bolt, [2]=InkB, [3]=InkC
    spawn_ink(100.0f, 100.0f, 10.0f, 5.0f); // 0
    spawn_bolt(200.0f);                     // 1
    spawn_ink(300.0f, 100.0f, 10.0f, 5.0f); // 2
    spawn_ink(400.0f, 100.0f, 10.0f, 5.0f); // 3
    CC_CHECK_EQ(pool.count(), 4U);
    CC_CHECK_EQ(pool.ink_count(), 3U);

    // Out-of-bounds despawn_dense safely no-ops.
    pool.despawn_dense(4U);
    CC_CHECK_EQ(pool.count(), 4U);
    CC_CHECK_EQ(pool.ink_count(), 3U);

    // Case A: Remove InkCloud at idx=0 when last (idx=3) is also InkCloud -> InkC moves to 0.
    pool.despawn_dense(0U);
    CC_CHECK_EQ(pool.count(), 3U);
    CC_CHECK_EQ(pool.ink_count(), 2U);
    CC_CHECK(pool.ray_blocked_by_ink({390.0f, 100.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 20.0f, cfg));
    CC_CHECK(!pool.ray_blocked_by_ink({90.0f, 100.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 20.0f, cfg));

    // Layout now: [0]=InkC(400), [1]=Bolt, [2]=InkB(300).
    // Case B: Remove non-ink Bolt at idx=1 when last (idx=2) is InkB -> InkB moves to 1.
    pool.despawn_dense(1U);
    CC_CHECK_EQ(pool.count(), 2U);
    CC_CHECK_EQ(pool.ink_count(), 2U);
    CC_CHECK(pool.ray_blocked_by_ink({290.0f, 100.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 20.0f, cfg));

    // Layout now: [0]=InkC(400), [1]=InkB(300).
    // Case C: Remove last element (idx=1) when it is InkCloud.
    pool.despawn_dense(1U);
    CC_CHECK_EQ(pool.count(), 1U);
    CC_CHECK_EQ(pool.ink_count(), 1U);
    CC_CHECK(!pool.ray_blocked_by_ink({290.0f, 100.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 20.0f, cfg));
    CC_CHECK(pool.ray_blocked_by_ink({390.0f, 100.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 20.0f, cfg));

    // Parity with rebuild_ink_index().
    cc::StateHasher h_inc, h_reb;
    pool.hash_state(h_inc);
    pool.rebuild_ink_index();
    pool.hash_state(h_reb);
    CC_CHECK_EQ(pool.ink_count(), 1U);
    CC_CHECK_EQ(h_inc.finish(), h_reb.finish());

    // 4. ray_ink_hit_distance & ray_blocked_by_ink edge cases.
    pool.clear();
    // Spawn far cloud first (x=40, r=4), then near cloud (x=20, r=3) -> earliest hit must be near cloud (20-3=17).
    spawn_ink(40.0f, 256.0f, 10.0f, 4.0f);
    spawn_ink(20.0f, 256.0f, 10.0f, 3.0f);

    const float t_multi = pool.ray_ink_hit_distance({0.0f, 256.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 50.0f, cfg);
    CC_CHECK_NEAR(t_multi, 17.0f, 1e-4f);

    // Origin inside cloud -> returns 0.0f immediately.
    CC_CHECK_EQ(pool.ray_ink_hit_distance({21.0f, 256.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 50.0f, cfg), 0.0f);
    CC_CHECK(pool.ray_blocked_by_ink({21.0f, 256.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 50.0f, cfg));

    // Toroidal seam ray: origin at x=510, dir +X, cloud at x=20, r=3 -> distance across seam is 22 - 3 = 19.
    const float t_seam = pool.ray_ink_hit_distance({510.0f, 256.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 30.0f, cfg);
    CC_CHECK_NEAR(t_seam, 19.0f, 1e-4f);

    // dist_lim <= 1e-4f -> returns dist_lim + 1.0f (unblocked).
    CC_CHECK(!pool.ray_blocked_by_ink({21.0f, 256.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 1e-4f, cfg));
    CC_CHECK_NEAR(pool.ray_ink_hit_distance({21.0f, 256.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 1e-4f, cfg), 1.0001f, 1e-5f);

    // Unblocked ray stops short before cloud (dist_lim = 15 < 17).
    CC_CHECK(!pool.ray_blocked_by_ink({0.0f, 256.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 15.0f, cfg));
    CC_CHECK_NEAR(pool.ray_ink_hit_distance({0.0f, 256.0f, 10.0f}, {1.0f, 0.0f, 0.0f}, 15.0f, cfg), 16.0f, 1e-4f);
}

void test_world_object_pool_handles_copy_consume_and_nearest() {
    const cc::WorldConfig cfg = make_test_cfg(cc::Topology::Toroidal);
    cc::WorldObjectPool wo;
    wo.init(cfg);

    CC_CHECK_EQ(wo.capacity(), 32U);
    CC_CHECK(wo.empty());

    // 1. Generational handle reuse & stale handle rejection.
    cc::WorldObjectDesc carc_d{};
    carc_d.kind = cc::ObjectKind::Carcass;
    carc_d.x = 50.0f; carc_d.y = 50.0f; carc_d.z = 5.0f;
    carc_d.biomass = 0.8f;

    const cc::WorldObjectHandle h1 = wo.spawn(carc_d, nullptr);
    CC_CHECK(h1.is_valid());
    CC_CHECK(wo.is_alive(h1));
    CC_CHECK_EQ(wo.resolve_dense(h1), 0U);
    CC_CHECK(wo.handle_at(0U) == h1);
    CC_CHECK_EQ(wo.slot_at(0U), h1.slot);
    CC_CHECK_EQ(wo.slot_at(1U), cc::WorldObjectHandle::kInvalidSlot);

    CC_CHECK(wo.despawn(h1));
    CC_CHECK(!wo.despawn(h1));
    CC_CHECK(!wo.is_alive(h1));
    CC_CHECK_EQ(wo.resolve_dense(h1), cc::WorldObjectHandle::kInvalidSlot);

    const cc::WorldObjectHandle h1_reused = wo.spawn(carc_d, nullptr);
    CC_CHECK(h1_reused.is_valid());
    CC_CHECK_EQ(h1_reused.slot, h1.slot);
    CC_CHECK(h1_reused.generation != h1.generation);
    CC_CHECK(!wo.is_alive(h1));
    CC_CHECK(wo.is_alive(h1_reused));

    // 2. copy_dense_entry swapping Egg (with egg_genome + kWorldObjectFlagHasGenome) into
    //    despawned Carcass slot, and vice versa.
    cc::Genome egg_g = cc::make_archetype_genome(3U);
    egg_g.traits.oviparity = 0.7654f;
    cc::WorldObjectDesc egg_d{};
    egg_d.kind = cc::ObjectKind::Egg;
    egg_d.x = 120.0f; egg_d.y = 60.0f; egg_d.z = 4.0f;
    egg_d.biomass = 0.4f;
    egg_d.energy = 25.0f;
    const cc::WorldObjectHandle h_egg = wo.spawn(egg_d, &egg_g);
    CC_CHECK(h_egg.is_valid());
    CC_CHECK_EQ(wo.resolve_dense(h_egg), 1U);
    CC_CHECK((wo.flags[1] & cc::kWorldObjectFlagHasGenome) != 0U);

    // Despawn Carcass at idx 0 -> Egg swaps from idx 1 into idx 0 with genome intact!
    CC_CHECK(wo.despawn(h1_reused));
    CC_CHECK_EQ(wo.count(), 1U);
    CC_CHECK_EQ(wo.resolve_dense(h_egg), 0U);
    CC_CHECK_EQ(wo.kind[0], static_cast<uint8_t>(cc::ObjectKind::Egg));
    CC_CHECK((wo.flags[0] & cc::kWorldObjectFlagHasGenome) != 0U);
    CC_CHECK_NEAR(wo.egg_genome[0].traits.oviparity, 0.7654f, 1e-6f);

    // Now spawn Carcass at idx 1, then despawn Egg at idx 0 -> Carcass moves to 0 without HasGenome!
    const cc::WorldObjectHandle h_carc2 = wo.spawn(carc_d, nullptr);
    CC_CHECK_EQ(wo.resolve_dense(h_carc2), 1U);
    CC_CHECK((wo.flags[1] & cc::kWorldObjectFlagHasGenome) == 0U);
    CC_CHECK(wo.despawn_dense(0U));
    CC_CHECK_EQ(wo.resolve_dense(h_carc2), 0U);
    CC_CHECK_EQ(wo.kind[0], static_cast<uint8_t>(cc::ObjectKind::Carcass));
    CC_CHECK((wo.flags[0] & cc::kWorldObjectFlagHasGenome) == 0U);

    // 3. consume_biomass & atomic_consume_biomass crossed_below_out single-trigger invariant.
    wo.clear();
    for (int mode = 0; mode < 2; ++mode) {
        cc::WorldObjectDesc cd = carc_d;
        cd.biomass = 0.30f;
        const auto hc = wo.spawn(cd, nullptr);
        const uint32_t d = wo.resolve_dense(hc);

        bool crossed = true;
        // Invalid inputs return 0 and clear crossed.
        CC_CHECK_EQ(
            mode == 0
                ? wo.consume_biomass(99U, 0.1f, &crossed, 0.12f)
                : wo.atomic_consume_biomass(99U, 0.1f, &crossed, 0.12f),
            0.0f
        );
        CC_CHECK(!crossed);

        crossed = true;
        CC_CHECK_EQ(
            mode == 0
                ? wo.consume_biomass(d, std::numeric_limits<float>::quiet_NaN(), &crossed, 0.12f)
                : wo.atomic_consume_biomass(d, -1.0f, &crossed, 0.12f),
            0.0f
        );
        CC_CHECK(!crossed);

        // Bite 1: 0.30 -> 0.20 (stays >= 0.12 -> crossed == false).
        const float t1 = (mode == 0)
            ? wo.consume_biomass(d, 0.10f, &crossed, 0.12f)
            : wo.atomic_consume_biomass(d, 0.10f, &crossed, 0.12f);
        CC_CHECK_NEAR(t1, 0.10f, 1e-6f);
        CC_CHECK(!crossed);

        // Bite 2: 0.20 -> 0.10 (crosses from >= 0.12 to < 0.12 -> crossed == true).
        const float t2 = (mode == 0)
            ? wo.consume_biomass(d, 0.10f, &crossed, 0.12f)
            : wo.atomic_consume_biomass(d, 0.10f, &crossed, 0.12f);
        CC_CHECK_NEAR(t2, 0.10f, 1e-6f);
        CC_CHECK(crossed);

        // Bite 3: 0.10 -> 0.00 (already < 0.12 -> MUST NOT re-trigger!).
        const float t3 = (mode == 0)
            ? wo.consume_biomass(d, 0.20f, &crossed, 0.12f)
            : wo.atomic_consume_biomass(d, 0.20f, &crossed, 0.12f);
        CC_CHECK_NEAR(t3, 0.10f, 1e-6f);
        CC_CHECK(!crossed);
        CC_CHECK_EQ(wo.biomass[d], 0.0f);

        // Bite 4 on empty biomass -> 0.0f, crossed == false.
        const float t4 = (mode == 0)
            ? wo.consume_biomass(d, 0.10f, &crossed, 0.12f)
            : wo.atomic_consume_biomass(d, 0.10f, &crossed, 0.12f);
        CC_CHECK_EQ(t4, 0.0f);
        CC_CHECK(!crossed);

        wo.despawn(hc);
    }

    // 4. find_nearest: kind_mask, skip_carried, near-zero biomass skip, toroidal wrap & rel_yaw, tie-break.
    wo.clear();
    cc::WorldObjectDesc obj_carried = carc_d;
    obj_carried.x = 10.0f; obj_carried.y = 256.0f; obj_carried.z = 0.0f;
    obj_carried.biomass = 0.5f;
    obj_carried.flags = cc::kWorldObjectFlagCarried;
    const auto h_carried = wo.spawn(obj_carried, nullptr); // idx 0

    cc::WorldObjectDesc obj_tiny = carc_d;
    obj_tiny.x = 11.0f; obj_tiny.y = 256.0f; obj_tiny.z = 0.0f;
    obj_tiny.biomass = 1e-6f; // <= 1e-5f -> skipped!
    (void)wo.spawn(obj_tiny, nullptr); // idx 1

    cc::WorldObjectDesc obj_egg{};
    obj_egg.kind = cc::ObjectKind::Egg;
    obj_egg.x = 12.0f; obj_egg.y = 256.0f; obj_egg.z = 0.0f;
    obj_egg.biomass = 0.4f;
    (void)wo.spawn(obj_egg, &egg_g); // idx 2

    cc::WorldObjectDesc obj_seam{};
    obj_seam.kind = cc::ObjectKind::FoodCache;
    obj_seam.x = 508.0f; obj_seam.y = 256.0f; obj_seam.z = 0.0f;
    obj_seam.biomass = 0.6f;
    const auto h_seam = wo.spawn(obj_seam, nullptr); // idx 3

    wo.rebuild_spatial_grid(cfg);

    const uint8_t mask_carc = static_cast<uint8_t>(1U << static_cast<uint8_t>(cc::ObjectKind::Carcass));
    const uint8_t mask_cache = static_cast<uint8_t>(1U << static_cast<uint8_t>(cc::ObjectKind::FoodCache));
    const uint8_t mask_all = 0x07U;

    // With skip_carried=true and mask_carc: carried(0) and near-zero(1) skipped -> invalid!
    CC_CHECK_EQ(wo.find_nearest(10.0f, 256.0f, 0.0f, 0.0f, 20.0f, mask_carc, true, cfg).index,
                cc::kInvalidObjectIdx);
    // With skip_carried=false -> picks carried(0).
    CC_CHECK_EQ(wo.find_nearest(10.0f, 256.0f, 0.0f, 0.0f, 20.0f, mask_carc, false, cfg).index,
                wo.resolve_dense(h_carried));

    // Query from (4, 256) facing +Y (yaw = +pi/2) for FoodCache across toroidal seam (508, 256 -> dx = -8).
    const auto q_seam = wo.find_nearest(4.0f, 256.0f, 0.0f, 0.5f * cc::kPi, 20.0f, mask_cache, true, cfg);
    CC_CHECK_EQ(q_seam.index, wo.resolve_dense(h_seam));
    CC_CHECK_NEAR(q_seam.distance, 8.0f, 1e-5f);
    // Vector (-8, 0) has world atan2 = pi; minus yaw (+pi/2) = +pi/2.
    CC_CHECK_NEAR(q_seam.rel_yaw, 0.5f * cc::kPi, 1e-5f);

    // Equidistant tie-breaking: Egg at x=12 (idx 2) vs FoodCache at x=508 (idx 3) from x=4? No, query at x=510?
    // From x=260? Let's test from x=4? 12-4=8, 508-4=-8 across seam! Exact 8.0 distance tie!
    // Smaller dense idx (Egg = 2 < FoodCache = 3) must win!
    const auto q_tie = wo.find_nearest(4.0f, 256.0f, 0.0f, 0.0f, 20.0f, mask_all, true, cfg);
    CC_CHECK_EQ(q_tie.index, 2U);

    // Summary & total_biomass parity.
    const auto sum = wo.compute_summary();
    CC_CHECK_EQ(sum.total, 4U);
    CC_CHECK_EQ(sum.carcasses, 2U);
    CC_CHECK_EQ(sum.eggs, 1U);
    CC_CHECK_EQ(sum.food_caches, 1U);
    CC_CHECK_NEAR(sum.total_biomass, wo.total_biomass(), 1e-9);
    CC_CHECK_NEAR(sum.total_biomass, 1.500001, 1e-5);
}

} // namespace

int main() {
    CC_RUN_TEST(test_acoustic_field_emit_capacity_clear_and_sanitization);
    CC_RUN_TEST(test_acoustic_field_sensing_tiebreak_medium_seam_and_kin);
    CC_RUN_TEST(test_world_effect_pool_reserve_ink_index_and_rays);
    CC_RUN_TEST(test_world_object_pool_handles_copy_consume_and_nearest);
    return cc_test::summary("test_world_pools_and_acoustics");
}
