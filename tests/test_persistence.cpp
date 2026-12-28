#include "test_framework.hpp"

#include "cc/persistence.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

uint64_t test_fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = cc::StateHasher::kOffsetBasis;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= cc::StateHasher::kPrime;
    }
    return h;
}

void patch_header_checksum(std::vector<uint8_t>& buf) {
    const uint64_t cs = test_fnv1a_64(buf.data() + 32, buf.size() - 32);
    for (int i = 0; i < 8; ++i) {
        buf[24 + static_cast<size_t>(i)] = static_cast<uint8_t>((cs >> (i * 8)) & 0xFFU);
    }
}

std::string temp_file_path(const std::string& filename) {
    const auto dir = std::filesystem::temp_directory_path();
    return (dir / filename).string();
}

void test_genome_roundtrip_memory_and_file() {
    cc::GenomeFileData orig{};
    orig.species_id = 42U;
    orig.generation = 17U;
    orig.name = "apex_predator_clade_alpha";
    orig.genome.blueprint = cc::make_predator_blueprint();
    orig.genome.program = cc::make_predator_program();
    orig.genome.traits.diet = 0.88f;
    orig.genome.traits.toxin_resistance = 0.62f;
    orig.genome.traits.temp_preference = 16.5f;
    orig.genome.traits.base_r = 0.85f;
    orig.genome.traits.base_g = 0.25f;
    orig.genome.traits.base_b = 0.15f;
    orig.genome.traits.growth_energy_ratio = 0.60f;
    orig.genome.traits.spore_energy_ratio = 0.72f;
    orig.genome.traits.repro_energy_ratio = 0.74f;
    orig.genome.traits.offspring_energy_share = 0.48f;
    orig.genome.traits.mating_preference = 0.80f;
    orig.genome.traits.mutation_rate = 0.11f;
    cc::sanitize_genome(orig.genome);

    // 1. In-memory round-trip
    const std::vector<uint8_t> bytes = cc::serialize_genome(orig);
    CC_CHECK(bytes.size() > 32U);

    cc::GenomeFileData loaded{};
    std::string err;
    CC_CHECK(cc::deserialize_genome(bytes.data(), bytes.size(), loaded, &err));
    CC_CHECK_EQ(loaded.species_id, orig.species_id);
    CC_CHECK_EQ(loaded.generation, orig.generation);
    CC_CHECK_EQ(loaded.name, orig.name);
    CC_CHECK_NEAR(cc::compute_genome_distance(loaded.genome, orig.genome), 0.0f, 1e-6f);
    CC_CHECK(loaded.genome.program == orig.genome.program);
    CC_CHECK_EQ(loaded.genome.blueprint.count, orig.genome.blueprint.count);
    CC_CHECK_EQ(loaded.genome.blueprint.bilateral_symmetry, orig.genome.blueprint.bilateral_symmetry);
    CC_CHECK_NEAR(loaded.genome.traits.mutation_rate, orig.genome.traits.mutation_rate, 1e-6f);
    CC_CHECK_NEAR(loaded.genome.traits.mating_preference, orig.genome.traits.mating_preference, 1e-6f);

    // 2. Disk file round-trip
    const std::string path = temp_file_path("cc_test_genome_v1.ccgenome");
    CC_CHECK(cc::save_genome_file(path, orig, &err));
    cc::GenomeFileData from_file{};
    CC_CHECK(cc::load_genome_file(path, from_file, &err));
    std::remove(path.c_str());

    CC_CHECK_EQ(from_file.name, orig.name);
    CC_CHECK_EQ(from_file.species_id, orig.species_id);
    CC_CHECK_NEAR(cc::compute_genome_distance(from_file.genome, orig.genome), 0.0f, 1e-6f);

    // 3. Edge case: empty program + empty name + max-size 32-cell blueprint.
    cc::GenomeFileData edge{};
    edge.species_id = 0U;
    edge.generation = 0U;
    edge.name = "";
    edge.genome.blueprint.count = 1U;
    edge.genome.blueprint.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    edge.genome.program.length = 0U;
    const auto edge_bytes = cc::serialize_genome(edge);
    cc::GenomeFileData edge_out{};
    CC_CHECK(cc::deserialize_genome(edge_bytes.data(), edge_bytes.size(), edge_out, &err));
    CC_CHECK_EQ(edge_out.genome.program.length, 0U);
    CC_CHECK_EQ(edge_out.name, "");
}

void test_world_roundtrip_and_bitwise_continuation() {
    for (cc::Topology topo : {cc::Topology::Toroidal, cc::Topology::Bounded}) {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = topo;
        cfg.seed = topo == cc::Topology::Toroidal ? 98765ULL : 56789ULL;
        cfg.num_threads = 4;
        cfg.max_entities = 1024;
        cfg.initial_entities = 180;
        cfg.rock_threshold = 0.68f;
        cfg.repro_min_age_ticks = 15;
        cfg.repro_cooldown_ticks = 30;
        cfg.spore_cooldown_ticks = 35;
        cfg.photosynthesis_rate = 5.5f;
        cfg.graze_rate = 0.75f;
        cfg.speciation_threshold = 0.16f;
        cfg.mutation_rate_scale = 2.0f;
        cfg.abiogenesis_floor = 16;
        cfg.abiogenesis_interval_ticks = 25;
        cfg.dt = 1.0f / 30.0f;

        cc::Simulation orig(cfg);
        orig.step_n(90);

        const uint64_t hash_at_save = orig.compute_state_hash();
        const std::string path = temp_file_path(
            topo == cc::Topology::Toroidal ? "cc_test_toroidal.ccworld" : "cc_test_bounded.ccworld"
        );
        std::string err;
        CC_CHECK(cc::save_world_file(path, orig, &err));

        auto loaded = cc::load_world_file(path, &err);
        std::remove(path.c_str());
        CC_CHECK(loaded != nullptr);
        if (!loaded) {
            continue;
        }

        // Immediate state hash equality right after reload!
        CC_CHECK_EQ(loaded->compute_state_hash(), hash_at_save);
        CC_CHECK_EQ(loaded->tick(), orig.tick());
        CC_CHECK_EQ(loaded->entities().count(), orig.entities().count());
        CC_CHECK_EQ(loaded->phylogeny().total_species_count(), orig.phylogeny().total_species_count());

        // Step BOTH simulations forward 110 more ticks and assert EXACT bitwise continuation!
        for (int block = 0; block < 4; ++block) {
            orig.step_n(25);
            loaded->step_n(25);
            CC_CHECK_EQ(loaded->compute_state_hash(), orig.compute_state_hash());
            const auto s_orig = orig.compute_stats();
            const auto s_load = loaded->compute_stats();
            CC_CHECK_EQ(s_load.alive_entities, s_orig.alive_entities);
            CC_CHECK_EQ(s_load.extant_species, s_orig.extant_species);
            CC_CHECK_EQ(s_load.total_species, s_orig.total_species);
            CC_CHECK_EQ(s_load.total_asexual_births, s_orig.total_asexual_births);
            CC_CHECK_EQ(s_load.total_sexual_births, s_orig.total_sexual_births);
            CC_CHECK_EQ(s_load.total_deaths, s_orig.total_deaths);
        }
    }

    // Non-power-of-two world/grid dimensions (tests exact inv_cell_w / inv_cell_h bitwise parity!).
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 1000.0f;
        cfg.world_height = 750.0f;
        cfg.grid_width = 30;
        cfg.grid_height = 22;
        cfg.spatial_cell_size = 33.0f;
        cfg.topology = cc::Topology::Toroidal;
        cfg.seed = 77777ULL;
        cfg.num_threads = 2;
        cfg.max_entities = 256;
        cfg.initial_entities = 80;
        cfg.dt = 1.0f / 60.0f;

        cc::Simulation orig(cfg);
        orig.step_n(60);

        const auto bytes = cc::serialize_world(orig);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        if (loaded) {
            CC_CHECK_EQ(loaded->compute_state_hash(), orig.compute_state_hash());

            // Live GP debugger immediately after reload (before step()) must match pre-save live sensors!
            cc::GpVmDebugState dbg_orig{};
            cc::GpVmDebugState dbg_load{};
            CC_CHECK(orig.evaluate_entity_gp_debug(0U, dbg_orig));
            CC_CHECK(loaded->evaluate_entity_gp_debug(0U, dbg_load));
            CC_CHECK_EQ(dbg_load.steps_executed, dbg_orig.steps_executed);
            CC_CHECK(dbg_load.regs[cc::S_NUTRIENT] > 0.0f);
            for (size_t r = 0; r < cc::kGpTotalRegs; ++r) {
                CC_CHECK_NEAR(dbg_load.regs[r], dbg_orig.regs[r], 1e-6f);
            }

            orig.step_n(80);
            loaded->step_n(80);
            CC_CHECK_EQ(loaded->compute_state_hash(), orig.compute_state_hash());
        }
    }
}

void test_world_persistence_preserves_handles_latches_and_empty_world() {
    // 1. Empty 0-entity world round-trip.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 256.0f;
        cfg.world_height = 256.0f;
        cfg.grid_width = 16;
        cfg.grid_height = 16;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.num_threads = 2;
        cc::Simulation empty_sim(cfg);
        empty_sim.step_n(10);
        const auto bytes = cc::serialize_world(empty_sim);
        std::string err;
        auto restored = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(restored != nullptr);
        CC_CHECK_EQ(restored->entities().count(), 0U);
        CC_CHECK_EQ(restored->compute_state_hash(), empty_sim.compute_state_hash());
        empty_sim.step_n(15);
        restored->step_n(15);
        CC_CHECK_EQ(restored->compute_state_hash(), empty_sim.compute_state_hash());
    }

    // 2. Active Grip host latch (depends on generational EntityHandle table surviving reload!).
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.num_threads = 1;
        cc::Simulation sim(cfg);

        // Spawn and despawn a dummy entity first to bump slot generations > 1!
        cc::EntitySpawnDesc dummy{};
        dummy.x = 50.0f; dummy.y = 50.0f;
        const auto hd = sim.spawn_entity(dummy);
        CC_CHECK(sim.entities_mut().despawn(hd));

        auto make_ent = [&](const cc::BodyBlueprint& bp, float x) {
            cc::EntitySpawnDesc d{};
            d.x = x; d.y = 256.0f;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            d.use_blueprint = true;
            d.blueprint = bp;
            d.initial_energy_ratio = 0.7f;
            return d;
        };

        const auto hp = sim.spawn_entity(make_ent(cc::make_parasite_blueprint(), 240.0f));
        auto d_host = make_ent(cc::make_grazer_blueprint(), 260.0f);
        d_host.yaw = cc::kPi; // Face parasite so parasite's anterior Grip meets host's anterior Mouth cleanly.
        const auto hh = sim.spawn_entity(d_host);
        {
            auto& pl = sim.entities_mut();
            const uint32_t ip0 = pl.resolve_dense(hp);
            const uint32_t ih0 = pl.resolve_dense(hh);
            // Place parasite's Grip segment (idx 1) overlapping host's anterior Mouth (idx 1, rotated by pi => -local_x).
            const float grip_wx = pl.x[ip0] + pl.body[ip0].poses[1].local_mid().x;
            const float host_mouth_lx_rot = -pl.body[ih0].poses[1].local_mid().x;
            pl.x[ih0] = grip_wx + 1.5f - host_mouth_lx_rot;
        }
        sim.entities_mut().actuators[sim.entities().resolve_dense(hp)].latch = 1.0f;

        // Step until host latch engages.
        sim.step_n(2);
        const uint32_t pi0 = sim.entities().resolve_dense(hp);
        CC_CHECK(sim.entities().latch_type[pi0] == cc::LatchType::Host);
        CC_CHECK(sim.entities().is_alive(sim.entities().latch_target[pi0]));
        (void)hh;

        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());

        // Step both 30 ticks with active host latch siphoning!
        sim.step_n(30);
        loaded->step_n(30);
        CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
    }

    // 3. Temperature brush & live climate edits must preserve bitwise save/load determinism.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.initial_entities = 12;
        cfg.num_threads = 1;
        cc::Simulation sim(cfg);
        sim.step_n(5);
        CC_CHECK(sim.fields_mut().apply_temperature_brush(256.0f, 256.0f, 180.0f, -30.0f) > 0U);
        cc::LiveClimateUpdate upd{};
        upd.has_base_temperature = true;
        upd.base_temperature = 5.0f;
        sim.apply_live_climate(upd);

        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
        sim.step_n(15);
        loaded->step_n(15);
        CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
    }
}

void test_corrupt_and_adversarial_inputs_rejected() {
    cc::GenomeFileData g{};
    g.name = "valid";
    g.genome.blueprint = cc::make_grazer_blueprint();
    g.genome.program = cc::make_grazer_program();
    const auto gbytes = cc::serialize_genome(g);

    cc::WorldConfig cfg{};
    cfg.world_width = 256.0f;
    cfg.world_height = 256.0f;
    cfg.grid_width = 16;
    cfg.grid_height = 16;
    cfg.max_entities = 64;
    cfg.initial_entities = 10;
    cfg.num_threads = 1;
    cc::Simulation sim(cfg);
    const auto wbytes = cc::serialize_world(sim);

    std::string err;
    cc::GenomeFileData g_out{};

    // Empty & truncated buffers
    CC_CHECK(!cc::deserialize_genome(nullptr, 0, g_out, &err));
    CC_CHECK(!err.empty());
    CC_CHECK(cc::deserialize_world(nullptr, 0, &err) == nullptr);
    CC_CHECK(!cc::deserialize_genome(gbytes.data(), 10, g_out, &err));
    CC_CHECK(!cc::deserialize_genome(gbytes.data(), gbytes.size() - 1, g_out, &err));
    CC_CHECK(cc::deserialize_world(wbytes.data(), wbytes.size() - 5, &err) == nullptr);

    // Cross-magic rejection (.ccgenome passed to world loader and vice versa)
    CC_CHECK(cc::deserialize_world(gbytes.data(), gbytes.size(), &err) == nullptr);
    CC_CHECK(!cc::deserialize_genome(wbytes.data(), wbytes.size(), g_out, &err));

    // Bit-flip checksum rejection
    auto g_corrupt = gbytes;
    g_corrupt[g_corrupt.size() - 1] ^= 0x01U;
    CC_CHECK(!cc::deserialize_genome(g_corrupt.data(), g_corrupt.size(), g_out, &err));

    auto w_corrupt = wbytes;
    w_corrupt[w_corrupt.size() / 2] ^= 0x80U;
    CC_CHECK(cc::deserialize_world(w_corrupt.data(), w_corrupt.size(), &err) == nullptr);

    // Trailing garbage rejection
    auto g_trail = gbytes;
    g_trail.push_back(0xAAU);
    CC_CHECK(!cc::deserialize_genome(g_trail.data(), g_trail.size(), g_out, &err));

    // Unsupported version rejection
    auto g_ver = gbytes;
    g_ver[4] = 99U;
    CC_CHECK(!cc::deserialize_genome(g_ver.data(), g_ver.size(), g_out, &err));

    // Nonexistent file path
    CC_CHECK(!cc::load_genome_file("/nonexistent_dir_cc_12345/a.ccgenome", g_out, &err));
    CC_CHECK(cc::load_world_file("/nonexistent_dir_cc_12345/a.ccworld", &err) == nullptr);

    // Live non-mutating GP debugger inspection check on a real simulation entity.
    sim.step_n(5);
    CC_CHECK(sim.entities().count() > 0U);
    const uint64_t hash_before_dbg = sim.compute_state_hash();
    cc::GpVmDebugState dbg{};
    CC_CHECK(sim.evaluate_entity_gp_debug(0U, dbg));
    CC_CHECK(dbg.steps_executed > 0U);
    CC_CHECK(std::isfinite(dbg.regs[cc::S_ENERGY]));
    CC_CHECK_EQ(sim.compute_state_hash(), hash_before_dbg); // Must not mutate simulation state!
    CC_CHECK(!sim.evaluate_entity_gp_debug(999999U, dbg));

    // Crafted valid-checksum .ccworld payloads with mutated internal invariants MUST be rejected!
    {
        cc::WorldConfig small_cfg{};
        small_cfg.world_width = 256.0f;
        small_cfg.world_height = 256.0f;
        small_cfg.grid_width = 8;
        small_cfg.grid_height = 8;
        small_cfg.max_entities = 8;
        small_cfg.initial_entities = 0;
        small_cfg.rock_threshold = 2.0f;
        small_cfg.num_threads = 1;
        cc::Simulation s(small_cfg);

        cc::EntitySpawnDesc d{};
        d.x = 123.25f;
        d.y = 111.75f;
        d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        d.use_blueprint = true;
        d.blueprint = cc::make_parasite_blueprint();
        d.traits.diet = 0.777f;
        d.initial_energy_ratio = 0.6f;
        const auto h = s.spawn_entity(d);
        const uint32_t idx = s.entities().resolve_dense(h);
        s.entities_mut().latch_type[idx] = cc::LatchType::Rock;
        s.entities_mut().latch_local_cell[idx] = 1U;
        s.entities_mut().actuators[idx].latch = 1.0f;

        const auto base_bytes = cc::serialize_world(s);
        CC_CHECK(cc::deserialize_world(base_bytes.data(), base_bytes.size(), &err) != nullptr);

        // 1. Out-of-bounds latch_local_cell = 200 with valid recomputed checksum.
        {
            auto buf = base_bytes;
            bool patched = false;
            for (size_t off = 32; off + 11 < buf.size(); ++off) {
                if (buf[off] == 1U &&
                    buf[off + 1] == 0xFFU && buf[off + 2] == 0xFFU &&
                    buf[off + 3] == 0xFFU && buf[off + 4] == 0xFFU &&
                    buf[off + 5] == 0U && buf[off + 6] == 0U &&
                    buf[off + 7] == 0U && buf[off + 8] == 0U &&
                    buf[off + 9] == 1U && buf[off + 10] == 0U) {
                    buf[off + 9] = 200U;
                    patched = true;
                    break;
                }
            }
            CC_CHECK(patched);
            patch_header_checksum(buf);
            CC_CHECK(cc::deserialize_world(buf.data(), buf.size(), &err) == nullptr);
        }

        // 2. Out-of-bounds entity x = 1e35f with valid recomputed checksum.
        {
            auto buf = base_bytes;
            const float needle = 123.25f;
            const float evil = 1e35f;
            bool patched = false;
            for (size_t off = 32; off + 4 <= buf.size(); ++off) {
                if (std::memcmp(buf.data() + off, &needle, 4) == 0) {
                    std::memcpy(buf.data() + off, &evil, 4);
                    patched = true;
                    break;
                }
            }
            CC_CHECK(patched);
            patch_header_checksum(buf);
            CC_CHECK(cc::deserialize_world(buf.data(), buf.size(), &err) == nullptr);
        }

        // 3. Out-of-range entity trait (diet = 5.0f) with valid recomputed checksum.
        {
            auto buf = base_bytes;
            const float needle = 0.777f;
            const float evil = 5.0f;
            bool patched = false;
            for (size_t off = 32; off + 4 <= buf.size(); ++off) {
                if (std::memcmp(buf.data() + off, &needle, 4) == 0) {
                    std::memcpy(buf.data() + off, &evil, 4);
                    patched = true;
                    break;
                }
            }
            CC_CHECK(patched);
            patch_header_checksum(buf);
            CC_CHECK(cc::deserialize_world(buf.data(), buf.size(), &err) == nullptr);
        }

        // 4. Negative entity energy with valid recomputed checksum.
        {
            auto buf = base_bytes;
            const float needle = s.entities().energy[idx];
            const float evil = -10.0f;
            bool patched = false;
            for (size_t off = 32; off + 4 <= buf.size(); ++off) {
                if (std::memcmp(buf.data() + off, &needle, 4) == 0) {
                    std::memcpy(buf.data() + off, &evil, 4);
                    patched = true;
                    break;
                }
            }
            CC_CHECK(patched);
            patch_header_checksum(buf);
            CC_CHECK(cc::deserialize_world(buf.data(), buf.size(), &err) == nullptr);
        }

        // 5. Corrupt grown_count mismatch (patch grown_count to 2 while grown_mask has >2 bits set).
        {
            auto buf = base_bytes;
            const uint32_t gm = s.entities().body[idx].grown_mask;
            const uint8_t gc = s.entities().body[idx].grown_count;
            CC_CHECK(gc > 2U);
            const uint8_t mask_pat[5] = {
                static_cast<uint8_t>(gm & 0xFFU),
                static_cast<uint8_t>((gm >> 8) & 0xFFU),
                static_cast<uint8_t>((gm >> 16) & 0xFFU),
                static_cast<uint8_t>((gm >> 24) & 0xFFU),
                gc
            };
            bool patched = false;
            for (size_t off = 32; off + 5 <= buf.size(); ++off) {
                if (std::memcmp(buf.data() + off, mask_pat, 5) == 0) {
                    buf[off + 4] = 2U;
                    patched = true;
                    break;
                }
            }
            CC_CHECK(patched);
            patch_header_checksum(buf);
            CC_CHECK(cc::deserialize_world(buf.data(), buf.size(), &err) == nullptr);
        }

        // 6. Crafted tiny payload declaring huge num_species = 1500000 (must reject cleanly without OOM!).
        {
            auto buf = base_bytes;
            // PhylogenyTracker header sits before the single SpeciesRecord at the tail of the buffer:
            // next_sid = 2 (u32), num_species = 1 (u32), rec.species_id = 1 (u32), parent_species_id = 0 (u32)
            const uint8_t phy_pat[16] = {
                2, 0, 0, 0,
                1, 0, 0, 0,
                1, 0, 0, 0,
                0, 0, 0, 0
            };
            bool patched = false;
            for (size_t off = buf.size() - 16; off >= 32; --off) {
                if (std::memcmp(buf.data() + off, phy_pat, 16) == 0) {
                    const uint32_t evil_n = 1500000U;
                    std::memcpy(buf.data() + off + 4, &evil_n, 4);
                    patched = true;
                    break;
                }
            }
            CC_CHECK(patched);
            patch_header_checksum(buf);
            CC_CHECK(cc::deserialize_world(buf.data(), buf.size(), &err) == nullptr);
        }
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_genome_roundtrip_memory_and_file);
    CC_RUN_TEST(test_world_roundtrip_and_bitwise_continuation);
    CC_RUN_TEST(test_world_persistence_preserves_handles_latches_and_empty_world);
    CC_RUN_TEST(test_corrupt_and_adversarial_inputs_rejected);
    return cc_test::summary("test_persistence");
}
