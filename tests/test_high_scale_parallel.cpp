#include "test_framework.hpp"

#include "cc/persistence.hpp"
#include "cc/protocol.hpp"
#include "cc/simulation.hpp"

#include <cmath>
#include <cstdint>

namespace {

#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
constexpr bool kUnderSanitizer = true;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
constexpr bool kUnderSanitizer = true;
#else
constexpr bool kUnderSanitizer = false;
#endif
#else
constexpr bool kUnderSanitizer = false;
#endif

void test_fast_parallel_8_thread_race_freedom_and_matter_conservation() {
    for (cc::Topology topo : {cc::Topology::Bounded, cc::Topology::Toroidal}) {
        cc::WorldConfig cfg{};
        cfg.topology = topo;
        cfg.map_preset = (topo == cc::Topology::Bounded) ? cc::MapPreset::Archipelago : cc::MapPreset::RiverDelta;
        cfg.start_origin = cc::StartOrigin::MultiHabitat;
        cfg.determinism_mode = cc::DeterminismMode::FastParallel;
        cfg.enable_sim_lod = true;
        cfg.perception_stride_ticks = 4;
        cfg.field_step_interval_ticks = 4;
        cfg.num_threads = 8;
        cfg.seed = (topo == cc::Topology::Bounded) ? 20261229ULL : 92216202ULL;

        if constexpr (kUnderSanitizer) {
            // Stay above all >=1024 and >=2048 parallel thresholds while keeping ASan/TSan runtime fast.
            cfg.world_width = 2048.0f;
            cfg.world_height = 2048.0f;
            cfg.grid_width = 128;
            cfg.grid_height = 128;
            cfg.initial_entities = 2200;
            cfg.max_entities = 4096;
            cfg.enable_micro_fauna = true;
            cfg.initial_micro_fauna = 2200;
            cfg.max_micro_fauna = 4096;
        } else {
            cfg.world_width = 6144.0f;
            cfg.world_height = 6144.0f;
            cfg.grid_width = 512;
            cfg.grid_height = 512;
            cfg.initial_entities = 12000;
            cfg.max_entities = 20000;
            cfg.enable_micro_fauna = true;
            cfg.initial_micro_fauna = 10000;
            cfg.max_micro_fauna = 16384;
        }

        // Encourage active combat, reproduction, grazing, and starvation churn across all 8 worker threads.
        cfg.repro_min_age_ticks = 5;
        cfg.repro_cooldown_ticks = 20;
        cfg.basal_energy_burn = 1.6f;
        cfg.graze_rate = 0.55f;

        cc::Simulation sim(cfg);

        // Seed an explicit latched host-parasite pair to exercise atomic host-latch collection under 8 threads.
        {
            const float cx = cfg.world_width * 0.5f;
            const float cy = cfg.world_height * 0.5f;
            const auto h_host = sim.spawn_archetype_at(5U, cx, cy, 11ULL);
            const auto h_para = sim.spawn_archetype_at(4U, cx + 4.0f, cy, 22ULL);
            if (h_host.is_valid() && h_para.is_valid()) {
                auto& pl = sim.entities_mut();
                const uint32_t ip = pl.resolve_dense(h_para);
                const uint32_t ih = pl.resolve_dense(h_host);
                if (ip != cc::EntityHandle::kInvalidSlot && ih != cc::EntityHandle::kInvalidSlot) {
                    pl.actuators[ip].latch = 1.0f;
                    pl.latch_type[ip] = cc::LatchType::Host;
                    pl.latch_target[ip] = h_host;
                    pl.latch_local_cell[ip] = 0U;
                    pl.latch_host_cell[ip] = 0U;
                }
            }
        }

        const cc::SimStats s0 = sim.compute_stats();
        CC_CHECK(s0.total_matter > 0.0);

        const uint64_t ticks = kUnderSanitizer ? 20ULL : 28ULL;
        sim.step_n(ticks);

        const cc::SimStats s1 = sim.compute_stats();
        CC_CHECK(s1.alive_entities > 0U);
        CC_CHECK((s1.total_asexual_births + s1.total_sexual_births + s1.total_deaths) > 0ULL);

        // Strict closed-system matter conservation across unlocked 4-color Phase 2A + atomic Phase 2D!
        const double rel_err = std::abs(s1.total_matter - s0.total_matter) / s0.total_matter;
        CC_CHECK(rel_err < 1e-4);

        // Finite 3D state invariants across all living organisms.
        const auto& pool = sim.entities();
        for (uint32_t i = 0; i < pool.count(); ++i) {
            CC_CHECK(std::isfinite(pool.x[i]) && std::isfinite(pool.y[i]) && std::isfinite(pool.z[i]));
            CC_CHECK(std::isfinite(pool.vx[i]) && std::isfinite(pool.vy[i]) && std::isfinite(pool.vz[i]));
            CC_CHECK(pool.energy[i] >= 0.0f && std::isfinite(pool.energy[i]));
            CC_CHECK(pool.biomass[i] >= 0.0f && std::isfinite(pool.biomass[i]));
        }

        // Exercise parallel capture_frame_snapshot + Camera-AOI dual-tier v3 delta encoding at high entity count.
        const auto snap = cc::capture_frame_snapshot(sim, 1U, false, false, 10U, 60.0f, false);
        CC_CHECK_EQ(snap.entities.size(), pool.count());

        cc::ClientViewState view{};
        view.has_view = true;
        view.cam_x = cfg.world_width * 0.5f;
        view.cam_y = cfg.world_height * 0.5f;
        view.aoi_radius = 650.0f;
        cc::DeltaEncoderState enc;
        const auto delta_kf = enc.encode_delta(snap, true, view);
        CC_CHECK(delta_kf.size() > 64U);
        CC_CHECK_EQ(delta_kf[0], static_cast<uint8_t>(cc::WireMsgType::FrameDelta));
        CC_CHECK_EQ(delta_kf[1], cc::kWireProtocolVersion);
        CC_CHECK((delta_kf[2] & cc::kFrameFlagHasMacro) != 0U);
    }
}

void test_strict_bitwise_1_vs_8_threads_large_parallel_grids() {
    auto make_cfg = [](uint32_t threads) {
        cc::WorldConfig cfg{};
        cfg.world_width = 2048.0f;
        cfg.world_height = 2048.0f;
        cfg.grid_width = 128;
        cfg.grid_height = 128;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = cc::MapPreset::RiverDelta;
        cfg.start_origin = cc::StartOrigin::MultiHabitat;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.initial_entities = 1350; // >= 1024 to exercise parallel SpatialHashGrid::rebuild + deterministic sort!
        cfg.max_entities = 2048;
        cfg.enable_micro_fauna = true;
        cfg.initial_micro_fauna = 1350; // >= 1024 to exercise parallel MicroFaunaPool::rebuild_spatial_grid!
        cfg.max_micro_fauna = 2048;
        cfg.num_threads = threads;
        cfg.seed = 778899ULL;
        return cfg;
    };

    cc::Simulation sim1(make_cfg(1U));
    cc::Simulation sim8(make_cfg(8U));
    CC_CHECK_EQ(sim1.compute_state_hash(), sim8.compute_state_hash());

    const uint64_t ticks = kUnderSanitizer ? 16ULL : 32ULL;
    sim1.step_n(ticks);
    sim8.step_n(ticks);
    CC_CHECK_EQ(sim1.compute_state_hash(), sim8.compute_state_hash());
    CC_CHECK_EQ(sim1.entities().count(), sim8.entities().count());
    CC_CHECK_EQ(sim1.micro_fauna().count(), sim8.micro_fauna().count());
}

void test_adaptive_sim_lod_instant_contact_and_inspect_promotion() {
    cc::WorldConfig cfg{};
    cfg.world_width = 1024.0f;
    cfg.world_height = 1024.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.erosion_droplets = 0;
    cfg.sea_level = 0.80f;
    cfg.terrain_height_scale = 80.0f;
    cfg.rock_threshold = 2.0f;
    cfg.current_strength = 0.0f;
    cfg.flow_drag = 0.0f;
    cfg.initial_entities = 0;
    cfg.max_entities = 32;
    cfg.enable_micro_fauna = false;
    cfg.enable_social = false;
    cfg.determinism_mode = cc::DeterminismMode::FastParallel;
    cfg.enable_sim_lod = true;
    cfg.num_threads = 2;

    cc::Simulation sim(cfg);
    const float water_z = sim.fields().sea_level_z() - 18.0f;

    // 1. Free-swimming cruiser far from rocks, terrain, and neighbors -> must enter Cruise30Hz after tick 0.
    cc::EntitySpawnDesc dc{};
    dc.x = 512.0f;
    dc.y = 512.0f;
    dc.z = water_z;
    dc.use_blueprint = true;
    dc.blueprint = cc::make_archetype_genome(0U).blueprint;
    dc.traits = cc::make_archetype_genome(0U).traits;
    dc.use_brain = true;
    dc.brain = cc::make_archetype_genome(0U).brain;
    dc.initial_energy_ratio = 0.85f;
    const auto hc = sim.spawn_entity(dc);
    CC_CHECK(hc.is_valid());

    // 2. Dormant organism isolated in water -> must enter DormantOrSpore.
    cc::EntitySpawnDesc dd = dc;
    dd.x = 200.0f;
    dd.y = 200.0f;
    dd.brain.synapse_count = 0U;
    dd.brain.output_bias.fill(0.0f);
    dd.brain.output_bias[cc::O_DORMANT - cc::kBrainOutputBase] = 3.5f;
    dd.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagDormant);
    const auto hd = sim.spawn_entity(dd);
    CC_CHECK(hd.is_valid());

    sim.step_n(3);
    const uint32_t ic = sim.entities().resolve_dense(hc);
    const uint32_t id = sim.entities().resolve_dense(hd);
    CC_CHECK_EQ(sim.entities().sim_lod_tier[ic], static_cast<uint8_t>(cc::SimLodTier::Cruise30Hz));
    CC_CHECK_EQ(sim.entities().sim_lod_tier[id], static_cast<uint8_t>(cc::SimLodTier::DormantOrSpore));

    // Selecting cruiser in inspector must immediately promote it to Active60Hz on the very next step!
    const uint64_t cruiser_eid = sim.entities().id[ic];
    sim.set_inspected_entity_id(cruiser_eid);
    sim.step();
    CC_CHECK_EQ(sim.entities().sim_lod_tier[sim.entities().resolve_dense(hc)], static_cast<uint8_t>(cc::SimLodTier::Active60Hz));

    // Unselecting returns cruiser to Cruise30Hz.
    sim.set_inspected_entity_id(0ULL);
    sim.step();
    CC_CHECK_EQ(sim.entities().sim_lod_tier[sim.entities().resolve_dense(hc)], static_cast<uint8_t>(cc::SimLodTier::Cruise30Hz));

    // Spawning an overlapping neighbor right on top of the dormant organism must immediately promote BOTH to Active60Hz!
    cc::EntitySpawnDesc dp = dc;
    dp.x = sim.entities().x[id] + 2.0f;
    dp.y = sim.entities().y[id];
    dp.z = sim.entities().z[id];
    const auto hp = sim.spawn_entity(dp);
    CC_CHECK(hp.is_valid());

    sim.step();
    CC_CHECK_EQ(sim.entities().sim_lod_tier[sim.entities().resolve_dense(hd)], static_cast<uint8_t>(cc::SimLodTier::Active60Hz));
    CC_CHECK_EQ(sim.entities().sim_lod_tier[sim.entities().resolve_dense(hp)], static_cast<uint8_t>(cc::SimLodTier::Active60Hz));
}

void test_continental_field_grid_localized_sculpt_and_sparse_pheromones() {
    cc::WorldConfig cfg{};
    cfg.world_width = kUnderSanitizer ? 8192.0f : 16384.0f;
    cfg.world_height = kUnderSanitizer ? 8192.0f : 16384.0f;
    cfg.grid_width = kUnderSanitizer ? 512U : 1024U;
    cfg.grid_height = kUnderSanitizer ? 512U : 1024U;
    cfg.erosion_droplets = 2000;
    cfg.initial_entities = 0;
    cfg.max_entities = 16;
    cfg.enable_micro_fauna = false;
    cfg.num_threads = 8;

    cc::Simulation sim(cfg);
    const float sx = cfg.world_width * 0.5f;
    const float sy = cfg.world_height * 0.5f;
    const float h_before = sim.fields().sample_height(sx, sy);

    const uint32_t touched = sim.apply_terrain_sculpt_brush(sx, sy, 64.0f, 30.0f);
    CC_CHECK(touched > 0U);
    CC_CHECK(sim.fields().sample_height(sx, sy) > h_before + 10.0f);

    cc::TerrainDirtyRect rect{};
    CC_CHECK(sim.fields_mut().consume_dirty_rect(rect));
    CC_CHECK(rect.valid);
    CC_CHECK((rect.x1 - rect.x0 + 1U) < 32U);
    CC_CHECK((rect.y1 - rect.y0 + 1U) < 32U);

    // Emit pheromone into a single cell via lock-free atomic_emit_pheromone and step sparse tiles.
    sim.fields_mut().atomic_emit_pheromone(0U, sx, sy, 12.0f);
    CC_CHECK(sim.fields().sample_pheromone(0U, sx, sy) > 1.0f);
    sim.step_n(4);
    CC_CHECK(sim.fields().sample_pheromone(0U, sx, sy) > 0.05f);
    CC_CHECK_EQ(sim.fields().sample_pheromone(0U, 64.0f, 64.0f), 0.0f);
}

} // namespace

int main() {
    CC_RUN_TEST(test_fast_parallel_8_thread_race_freedom_and_matter_conservation);
    CC_RUN_TEST(test_strict_bitwise_1_vs_8_threads_large_parallel_grids);
    CC_RUN_TEST(test_adaptive_sim_lod_instant_contact_and_inspect_promotion);
    CC_RUN_TEST(test_continental_field_grid_localized_sculpt_and_sparse_pheromones);
    return cc_test::summary("test_high_scale_parallel");
}
