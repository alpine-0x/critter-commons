#include "test_framework.hpp"

#include "cc/persistence.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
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
    orig.genome.brain = cc::make_aquatic_hunter_brain();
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
    CC_CHECK(loaded.genome.brain == orig.genome.brain);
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

    // 3. Edge case: empty brain + empty name + 1-segment blueprint.
    cc::GenomeFileData edge{};
    edge.species_id = 0U;
    edge.generation = 0U;
    edge.name = "";
    edge.genome.blueprint.count = 1U;
    edge.genome.blueprint.segments[0] = cc::sanitize_segment(cc::SegmentGene{}, true);
    edge.genome.brain.synapse_count = 0U;
    const auto edge_bytes = cc::serialize_genome(edge);
    cc::GenomeFileData edge_out{};
    CC_CHECK(cc::deserialize_genome(edge_bytes.data(), edge_bytes.size(), edge_out, &err));
    CC_CHECK_EQ(edge_out.genome.brain.synapse_count, 0U);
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
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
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
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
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

            // Live CTRNN debugger immediately after reload (before step()) must match pre-save live sensors!
            cc::BrainDebugState dbg_orig{};
            cc::BrainDebugState dbg_load{};
            CC_CHECK(orig.evaluate_entity_brain_debug(0U, dbg_orig));
            CC_CHECK(loaded->evaluate_entity_brain_debug(0U, dbg_load));
            CC_CHECK(dbg_load.nodes[cc::S_NUTRIENT] > 0.0f);
            for (size_t r = 0; r < cc::kBrainTotalNodes; ++r) {
                CC_CHECK_NEAR(dbg_load.nodes[r], dbg_orig.nodes[r], 1e-6f);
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
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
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
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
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
            pl.z[ih0] = pl.z[ip0];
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
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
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
    g.genome.brain = cc::make_aquatic_grazer_brain();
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

    // Live non-mutating CTRNN debugger inspection check on a real simulation entity.
    sim.step_n(5);
    CC_CHECK(sim.entities().count() > 0U);
    const uint64_t hash_before_dbg = sim.compute_state_hash();
    cc::BrainDebugState dbg{};
    CC_CHECK(sim.evaluate_entity_brain_debug(0U, dbg));
    CC_CHECK(std::isfinite(dbg.nodes[cc::S_ENERGY]));
    CC_CHECK_EQ(sim.compute_state_hash(), hash_before_dbg); // Must not mutate simulation state!
    CC_CHECK(!sim.evaluate_entity_brain_debug(999999U, dbg));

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

void test_persistence_v2_3d_fields_config_and_sculpt_continuation() {
    CC_CHECK_EQ(cc::kGenomeFormatVersion, 3U);
    CC_CHECK_EQ(cc::kWorldFormatVersion, 3U);

    // Reject unsupported format version headers for .ccgenome.
    {
        cc::GenomeFileData gd{};
        gd.name = "v3_check";
        gd.genome = cc::make_archetype_genome(5);
        auto gbytes = cc::serialize_genome(gd);
        CC_CHECK_EQ(gbytes[4], 3U);
        gbytes[4] = 99U; // Forge invalid version header
        cc::GenomeFileData out{};
        std::string err;
        CC_CHECK(!cc::deserialize_genome(gbytes.data(), gbytes.size(), out, &err));
    }

    // Roundtrip FastParallel v3 scaling config fields + Q3.12 int16_t live_weights_q.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.initial_entities = 24;
        cfg.max_entities = 64;
        cfg.determinism_mode = cc::DeterminismMode::FastParallel;
        cfg.perception_stride_ticks = 3;
        cfg.field_step_interval_ticks = 5;
        cfg.enable_sim_lod = false;
        cfg.brain_cruise_stride_ticks = 3;
        cfg.fk_cruise_stride_ticks = 3;
        cfg.num_threads = 2;

        cc::Simulation fast_sim(cfg);
        fast_sim.step_n(12);
        const uint64_t h_saved = fast_sim.compute_state_hash();
        const auto bytes = cc::serialize_world(fast_sim);
        CC_CHECK_EQ(bytes[4], 3U);
        std::string err;
        auto fast_loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(fast_loaded != nullptr);
        if (fast_loaded) {
            CC_CHECK(fast_loaded->config().determinism_mode == cc::DeterminismMode::FastParallel);
            CC_CHECK_EQ(fast_loaded->config().perception_stride_ticks, 3U);
            CC_CHECK_EQ(fast_loaded->config().field_step_interval_ticks, 5U);
            CC_CHECK(!fast_loaded->config().enable_sim_lod);
            CC_CHECK_EQ(fast_loaded->config().brain_cruise_stride_ticks, 3U);
            CC_CHECK_EQ(fast_loaded->config().fk_cruise_stride_ticks, 3U);
            CC_CHECK_EQ(fast_loaded->compute_state_hash(), h_saved);
        }
    }

    // Roundtrip 3D multi-preset worlds with custom 3D physics params + live terrain sculpting.
    const std::vector<std::pair<cc::MapPreset, cc::StartOrigin>> cases = {
        {cc::MapPreset::RiverDelta, cc::StartOrigin::MultiHabitat},
        {cc::MapPreset::CanyonOasis, cc::StartOrigin::AquaticOrigin},
        {cc::MapPreset::VolcanicAtoll, cc::StartOrigin::MultiHabitat},
        {cc::MapPreset::AlpineLakes, cc::StartOrigin::MultiHabitat},
    };

    for (const auto& [preset, origin] : cases) {
        cc::WorldConfig cfg{};
        cfg.world_width = 768.0f;
        cfg.world_height = 768.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = preset;
        cfg.start_origin = origin;
        cfg.sea_level = 0.44f;
        cfg.terrain_height_scale = 140.0f;
        cfg.erosion_droplets = 4000;
        cfg.gravity = 88.0f;
        cfg.buoyancy_strength = 112.0f;
        cfg.water_drag = 1.75f;
        cfg.ground_friction = 4.2f;
        cfg.oxygen_drain_rate = 0.11f;
        cfg.desiccation_rate = 0.06f;
        cfg.seed = 8080ULL + static_cast<uint64_t>(preset);
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 4;
        cfg.max_entities = 256;
        cfg.initial_entities = 64;
        cfg.dt = 1.0f / 60.0f;

        cc::Simulation orig(cfg);
        orig.step_n(30);
        // Sculpt terrain live before saving to verify exact 3D sculpted terrain + biome + normal persistence!
        CC_CHECK(orig.apply_terrain_sculpt_brush(384.0f, 384.0f, 80.0f, 35.0f) > 0U);
        orig.step_n(15);

        const auto bytes = cc::serialize_world(orig);
        CC_CHECK_EQ(bytes[4], cc::kWorldFormatVersion);

        // Verify unsupported version header is rejected on world buffer too.
        {
            auto bad_ver_buf = bytes;
            bad_ver_buf[4] = 2U;
            std::string bad_ver_err;
            CC_CHECK(cc::deserialize_world(bad_ver_buf.data(), bad_ver_buf.size(), &bad_ver_err) == nullptr);
        }

        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        if (!loaded) {
            continue;
        }

        CC_CHECK(loaded->config().map_preset == preset);
        CC_CHECK(loaded->config().start_origin == origin);
        CC_CHECK_NEAR(loaded->config().sea_level, cfg.sea_level, 1e-6f);
        CC_CHECK_NEAR(loaded->config().terrain_height_scale, cfg.terrain_height_scale, 1e-6f);
        CC_CHECK_NEAR(loaded->config().gravity, cfg.gravity, 1e-6f);
        CC_CHECK_NEAR(loaded->config().buoyancy_strength, cfg.buoyancy_strength, 1e-6f);
        CC_CHECK_NEAR(loaded->config().water_drag, cfg.water_drag, 1e-6f);
        CC_CHECK_NEAR(loaded->config().ground_friction, cfg.ground_friction, 1e-6f);
        CC_CHECK_NEAR(loaded->config().oxygen_drain_rate, cfg.oxygen_drain_rate, 1e-6f);
        CC_CHECK_NEAR(loaded->config().desiccation_rate, cfg.desiccation_rate, 1e-6f);
        CC_CHECK_EQ(loaded->compute_state_hash(), orig.compute_state_hash());

        // Exact bitwise continuation for 75 more ticks!
        orig.step_n(75);
        loaded->step_n(75);
        CC_CHECK_EQ(loaded->compute_state_hash(), orig.compute_state_hash());
    }

    // Verify manual legacy actuators.thrust, live mutate_entity_by_id, and immediate post-sculpt
    // save/load (zero ticks between mutation/sculpt and save) preserve exact bitwise continuation.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 4242ULL;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 2;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 20.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.dt = 1.0f / 60.0f;
        cc::Simulation sim(cfg);

        cc::EntitySpawnDesc d1{};
        d1.x = 150.0f;
        d1.y = 256.0f;
        d1.use_blueprint = true;
        d1.blueprint = cc::make_quadruped_grazer_blueprint();
        d1.traits = cc::make_quadruped_grazer_traits();
        d1.initial_energy_ratio = 0.9f;
        d1.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        const auto h1 = sim.spawn_entity(d1);

        cc::EntitySpawnDesc d2 = d1;
        d2.x = 256.0f;
        d2.y = 256.0f;
        const auto h2 = sim.spawn_entity(d2);

        // Set legacy actuators.thrust without setting gait_drive on h1.
        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h1)].thrust = 1.0f;
        pool.actuators[pool.resolve_dense(h1)].gait_drive = 0.0f;

        sim.step_n(10);
        const uint64_t eid2 = sim.entities().id[sim.entities().resolve_dense(h2)];
        CC_CHECK(sim.mutate_entity_by_id(eid2, 2.5f, 77ULL));
        CC_CHECK(sim.apply_terrain_sculpt_brush(256.0f, 256.0f, 48.0f, 25.0f) > 0U);

        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        if (loaded) {
            CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
            sim.step_n(40);
            loaded->step_n(40);
            CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
            CC_CHECK(loaded->entities().x[loaded->entities().resolve_dense(h1)] > 155.0f);
        }
    }
}

void test_mutate_active_entity_near_neighbor_save_load_determinism() {
    for (int mode = 0; mode < 2; ++mode) {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 9191ULL + static_cast<uint64_t>(mode) * 13ULL;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 2;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 16.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cfg.dt = 1.0f / 60.0f;
        cc::Simulation sim(cfg);

        // Entity A: active limbed predator with strong non-zero actuators & CPG phase.
        cc::EntitySpawnDesc da{};
        da.x = 256.0f;
        da.y = 256.0f;
        da.yaw = 0.25f;
        da.gait_phase = 1.15f;
        da.use_blueprint = true;
        da.blueprint = cc::make_raptorial_predator_blueprint();
        da.traits = cc::make_raptorial_predator_traits();
        da.use_brain = true;
        da.brain = cc::make_archetype_genome(6).brain;
        da.initial_energy_ratio = 0.9f;
        da.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        const auto ha = sim.spawn_entity(da);

        // Entity B: GP-controlled sighted neighbor positioned right next to A (narrowphase + 3D Eye LOS).
        cc::EntitySpawnDesc db{};
        db.x = 266.0f;
        db.y = 256.5f;
        db.yaw = cc::kPi;
        db.gait_phase = 0.40f;
        db.use_blueprint = true;
        db.blueprint = cc::make_quadruped_grazer_blueprint();
        db.traits = cc::make_quadruped_grazer_traits();
        db.use_brain = true;
        db.brain = cc::make_archetype_genome(5).brain;
        db.initial_energy_ratio = 0.9f;
        db.flags = cc::kEntityFlagAlive;
        const auto hb = sim.spawn_entity(db);

        {
            auto& pool = sim.entities_mut();
            const uint32_t ia = pool.resolve_dense(ha);
            pool.actuators[ia].gait_drive = 1.0f;
            pool.actuators[ia].turn = 0.85f;
            pool.actuators[ia].pitch_jump = 0.80f;
            pool.actuators[ia].limb_action = 1.0f;
        }

        // Advance a few ticks so both have live 3D kinematics, non-zero actuators, and proximity.
        sim.step_n(6);
        const uint32_t ia_pre = sim.entities().resolve_dense(ha);
        const uint32_t ib_pre = sim.entities().resolve_dense(hb);
        CC_CHECK(ia_pre != cc::EntityHandle::kInvalidSlot);
        CC_CHECK(ib_pre != cc::EntityHandle::kInvalidSlot);

        // Ensure A stays right next to B before mutation so Pass 1A narrowphase & vision immediately
        // depend on A's post-mutation articulated segment poses.
        {
            auto& pool = sim.entities_mut();
            pool.x[ia_pre] = pool.x[ib_pre] - 9.0f;
            pool.y[ia_pre] = pool.y[ib_pre];
            pool.z[ia_pre] = pool.z[ib_pre];
            pool.actuators[ia_pre].gait_drive = 1.0f;
            pool.actuators[ia_pre].turn = -0.75f;
            pool.actuators[ia_pre].pitch_jump = 0.85f;
            pool.actuators[ia_pre].limb_action = 1.0f;
        }

        if (mode == 0) {
            CC_CHECK(sim.mutate_entity_by_id(sim.entities().id[ia_pre], 2.5f, 123ULL));
        } else {
            CC_CHECK(sim.mutate_in_radius(sim.entities().x[ia_pre], sim.entities().y[ia_pre], 4.0f, 2.5f, 456ULL) >= 1U);
        }

        // Save and reload IMMEDIATELY (zero ticks after mutation).
        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        if (!loaded) {
            continue;
        }

        CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());

        // Verify exact bitwise segment pose parity between live and reloaded entity A immediately on load!
        const uint32_t ia_live = sim.entities().resolve_dense(ha);
        const uint32_t ia_load = loaded->entities().resolve_dense(ha);
        CC_CHECK_EQ(ia_live, ia_load);
        const auto& bp_a = sim.entities().blueprint[ia_live];
        const auto& body_live = sim.entities().body[ia_live];
        const auto& body_load = loaded->entities().body[ia_load];
        for (uint32_t k = 0; k < bp_a.count; ++k) {
            if (!body_live.is_segment_grown(k)) {
                continue;
            }
            CC_CHECK_EQ(body_load.poses[k].local_joint.x, body_live.poses[k].local_joint.x);
            CC_CHECK_EQ(body_load.poses[k].local_joint.y, body_live.poses[k].local_joint.y);
            CC_CHECK_EQ(body_load.poses[k].local_joint.z, body_live.poses[k].local_joint.z);
            CC_CHECK_EQ(body_load.poses[k].local_tip.x, body_live.poses[k].local_tip.x);
            CC_CHECK_EQ(body_load.poses[k].local_tip.y, body_live.poses[k].local_tip.y);
            CC_CHECK_EQ(body_load.poses[k].local_tip.z, body_live.poses[k].local_tip.z);
            CC_CHECK_EQ(body_load.poses[k].local_orient.w, body_live.poses[k].local_orient.w);
            CC_CHECK_EQ(body_load.poses[k].local_orient.x, body_live.poses[k].local_orient.x);
            CC_CHECK_EQ(body_load.poses[k].local_orient.y, body_live.poses[k].local_orient.y);
            CC_CHECK_EQ(body_load.poses[k].local_orient.z, body_live.poses[k].local_orient.z);
        }

        // Verify live CTRNN debugger (3-slot vision + acoustics + sensors) matches immediately after reload.
        const uint32_t ib_live = sim.entities().resolve_dense(hb);
        const uint32_t ib_load = loaded->entities().resolve_dense(hb);
        cc::BrainDebugState dbg_live{};
        cc::BrainDebugState dbg_load{};
        CC_CHECK(sim.evaluate_entity_brain_debug(ib_live, dbg_live));
        CC_CHECK(loaded->evaluate_entity_brain_debug(ib_load, dbg_load));
        for (size_t r = 0; r < cc::kBrainTotalNodes; ++r) {
            CC_CHECK_EQ(dbg_load.nodes[r], dbg_live.nodes[r]);
        }

        // Verify exact bitwise continuation across the critical first tick and 35 subsequent ticks!
        sim.step();
        loaded->step();
        CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());

        sim.step_n(35);
        loaded->step_n(35);
        CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
    }
}

void test_mutate_host_with_latched_parasite_and_custom_single_segment_hp_persistence() {
    // Part A: Mutating a living host (via mutate_entity_by_id or mutate_in_radius) while a parasite
    // is latched onto a distal segment must detach incoming host latches so immediate .ccworld
    // serialization/deserialization never fails with out-of-bounds latch_host_cell and continues bitwise-identically.
    for (int mode = 0; mode < 2; ++mode) {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 6161ULL + static_cast<uint64_t>(mode);
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 2;
        cfg.max_entities = 32;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 12.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.current_strength = 0.0f;
        cfg.flow_drag = 0.0f;
        cfg.basal_energy_burn = 0.0f;
        cfg.desiccation_rate = 0.0f;
        cfg.dt = 1.0f / 60.0f;
        cc::Simulation sim(cfg);

        cc::EntitySpawnDesc dh{};
        dh.x = 256.0f;
        dh.y = 256.0f;
        dh.use_blueprint = true;
        dh.blueprint = cc::make_quadruped_grazer_blueprint();
        dh.traits = cc::make_quadruped_grazer_traits();
        dh.initial_energy_ratio = 0.9f;
        dh.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        const auto hh = sim.spawn_entity(dh);

        cc::EntitySpawnDesc dp{};
        dp.x = 262.0f;
        dp.y = 256.0f;
        dp.yaw = cc::kPi;
        dp.use_blueprint = true;
        dp.blueprint = cc::make_coastal_parasite_blueprint();
        dp.traits = cc::make_coastal_parasite_traits();
        dp.initial_energy_ratio = 0.9f;
        dp.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        const auto hp = sim.spawn_entity(dp);

        // Explicitly bind parasite onto the host's last segment (worst-case for blueprint pruning).
        {
            auto& pool = sim.entities_mut();
            const uint32_t ih = pool.resolve_dense(hh);
            const uint32_t ip = pool.resolve_dense(hp);
            uint8_t grip_seg = 0;
            for (uint32_t k = 0; k < pool.blueprint[ip].count; ++k) {
                if (pool.blueprint[ip].segments[k].type == cc::OrganType::Grip) {
                    grip_seg = static_cast<uint8_t>(k);
                    break;
                }
            }
            CC_CHECK(grip_seg > 0U);
            pool.actuators[ip].latch = 1.0f;
            pool.latch_type[ip] = cc::LatchType::Host;
            pool.latch_target[ip] = hh;
            pool.latch_local_cell[ip] = grip_seg;
            pool.latch_host_cell[ip] = static_cast<uint8_t>(pool.blueprint[ih].count - 1U);
        }

        // Apply aggressive mutations until the host's blueprint count shrinks strictly below original last index.
        const uint32_t ih0 = sim.entities().resolve_dense(hh);
        const uint8_t orig_last = static_cast<uint8_t>(sim.entities().blueprint[ih0].count - 1U);
        const cc::Genome orig_host_g = sim.extract_genome(ih0);
        bool shrunk = false;
        for (uint64_t salt = 1; salt <= 200; ++salt) {
            if (mode == 0) {
                CC_CHECK(sim.mutate_entity_by_id(sim.entities().id[ih0], 6.0f, salt));
            } else {
                CC_CHECK(sim.mutate_in_radius(sim.entities().x[ih0], sim.entities().y[ih0], 2.0f, 6.0f, salt) >= 1U);
            }
            // Incoming parasite latch must already be detached immediately on the first mutation.
            CC_CHECK(sim.entities().latch_type[sim.entities().resolve_dense(hp)] == cc::LatchType::None);
            if (sim.entities().blueprint[sim.entities().resolve_dense(hh)].count <= orig_last) {
                shrunk = true;
                break;
            }
            // If a random mutation grew the blueprint instead of pruning, restore baseline count
            // for the next trial salt so we deterministically exercise the blueprint-shrinking path.
            if (sim.entities().blueprint[sim.entities().resolve_dense(hh)].count > orig_host_g.blueprint.count) {
                auto& pool = sim.entities_mut();
                const uint32_t ih_cur = pool.resolve_dense(hh);
                pool.blueprint[ih_cur] = orig_host_g.blueprint;
                cc::init_body_state(pool.body[ih_cur], orig_host_g.blueprint, orig_host_g.blueprint.count, cfg.linear_drag);
                pool.sync_body_scalars(ih_cur);
            }
        }
        CC_CHECK(shrunk);

        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        if (loaded) {
            CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
            sim.step_n(20);
            loaded->step_n(20);
            CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
        }
    }

    // Part B: Single-segment entity spawned with custom max_hp/hp (> default Core segment_max_hp)
    // must roundtrip segment_hp[0] and state hash bit-for-bit without silent clamping.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 16;
        cfg.grid_height = 16;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.seed = 7272ULL;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 1;
        cfg.max_entities = 16;
        cfg.initial_entities = 0;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 12.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.dt = 1.0f / 60.0f;
        cc::Simulation sim(cfg);

        cc::EntitySpawnDesc d{};
        d.x = 256.0f;
        d.y = 256.0f;
        d.use_blueprint = false;
        d.max_hp = 100.0f;
        d.hp = 100.0f;
        d.max_energy = 150.0f;
        d.energy = 120.0f;
        d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        const auto h = sim.spawn_entity(d);

        const uint32_t i_live = sim.entities().resolve_dense(h);
        CC_CHECK_NEAR(sim.entities().body[i_live].segment_hp[0], 100.0f, 1e-6f);

        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        if (loaded) {
            const uint32_t i_load = loaded->entities().resolve_dense(h);
            CC_CHECK_EQ(loaded->entities().body[i_load].segment_hp[0], sim.entities().body[i_live].segment_hp[0]);
            CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
            sim.step_n(20);
            loaded->step_n(20);
            CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
            CC_CHECK(loaded->entities().hp[loaded->entities().resolve_dense(h)] > 95.0f);
        }
    }
}

void test_deserialize_world_thread_override_determinism() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Bounded;
    cfg.map_preset = cc::MapPreset::RiverDelta;
    cfg.start_origin = cc::StartOrigin::MultiHabitat;
    cfg.seed = 9191ULL;
    cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
    cfg.num_threads = 4;
    cfg.initial_entities = 60;
    cfg.max_entities = 256;

    cc::Simulation sim(cfg);
    sim.step_n(25);
    const auto bytes = cc::serialize_world(sim);

    std::string err;
    auto loaded_default = cc::deserialize_world(bytes.data(), bytes.size(), &err);
    auto loaded_1t = cc::deserialize_world(bytes.data(), bytes.size(), &err, 1U);
    auto loaded_2t = cc::deserialize_world(bytes.data(), bytes.size(), &err, 2U);
    CC_CHECK(loaded_default != nullptr);
    CC_CHECK(loaded_1t != nullptr);
    CC_CHECK(loaded_2t != nullptr);
    if (loaded_default && loaded_1t && loaded_2t) {
        CC_CHECK_EQ(loaded_default->thread_count(), 4U);
        CC_CHECK_EQ(loaded_1t->thread_count(), 1U);
        CC_CHECK_EQ(loaded_2t->thread_count(), 2U);

        sim.step_n(30);
        loaded_1t->step_n(30);
        loaded_2t->step_n(30);
        CC_CHECK_EQ(loaded_1t->compute_state_hash(), sim.compute_state_hash());
        CC_CHECK_EQ(loaded_2t->compute_state_hash(), sim.compute_state_hash());
    }
}

void test_milestone_b_world_effects_and_patterns_persistence() {
    // 1. .ccgenome round-trip preserves skin pattern traits & new OrganTypes (VocalSac..Crest)
    {
        cc::GenomeFileData gd{};
        gd.species_id = 42U;
        gd.generation = 7U;
        gd.name = "abyssal_eel_v3";
        gd.genome = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::AbyssalSerpent));
        gd.genome.traits.pattern_type = static_cast<uint8_t>(cc::SkinPatternType::BiolumBands);
        gd.genome.traits.pattern_scale = 0.72f;
        gd.genome.traits.pattern_contrast = 0.91f;

        const auto bytes = cc::serialize_genome(gd);
        cc::GenomeFileData out{};
        std::string err;
        CC_CHECK(cc::deserialize_genome(bytes.data(), bytes.size(), out, &err));
        CC_CHECK_EQ(out.genome.traits.pattern_type, gd.genome.traits.pattern_type);
        CC_CHECK_NEAR(out.genome.traits.pattern_scale, gd.genome.traits.pattern_scale, 1e-6f);
        CC_CHECK_NEAR(out.genome.traits.pattern_contrast, gd.genome.traits.pattern_contrast, 1e-6f);
        CC_CHECK_EQ(out.genome.blueprint.count, gd.genome.blueprint.count);
    }

    // 2. .ccworld round-trip preserves active WorldEffectPool (including InkCloud index!) & stun/web/cooldowns
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Toroidal;
        cfg.seed = 4242ULL;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 2;
        cfg.initial_entities = 0;
        cfg.max_entities = 32;
        cfg.initial_micro_fauna = 0;
        cfg.enable_ecology = false;
        cfg.sea_level = 0.85f;
        cfg.terrain_height_scale = 80.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;

        cc::Simulation sim(cfg);
        auto spawn_arch = [&](cc::ArchetypeKind kind, float x, float y) {
            cc::EntitySpawnDesc d{};
            d.x = x;
            d.y = y;
            d.z = sim.fields().sea_level_z() - 18.0f;
            d.use_blueprint = true;
            d.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(kind));
            d.traits = cc::make_archetype_traits(static_cast<uint32_t>(kind));
            d.initial_energy_ratio = 0.9f;
            d.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            return sim.spawn_entity(d);
        };

        const auto h_ink = spawn_arch(cc::ArchetypeKind::AquaticGrazer, 200.0f, 256.0f);
        const auto h_eel = spawn_arch(cc::ArchetypeKind::AbyssalSerpent, 224.0f, 256.0f);
        const auto h_frog = spawn_arch(cc::ArchetypeKind::SaltatorialHopper, 240.0f, 256.0f);

        auto& pool = sim.entities_mut();
        pool.actuators[pool.resolve_dense(h_ink)].launch = 0.95f;
        pool.actuators[pool.resolve_dense(h_eel)].shock = 0.95f;
        pool.actuators[pool.resolve_dense(h_frog)].vocal = 0.95f;
        pool.web_ticks[pool.resolve_dense(h_eel)] = 80U;
        pool.web_anchor_x[pool.resolve_dense(h_eel)] = 220.0f;
        pool.web_anchor_y[pool.resolve_dense(h_eel)] = 256.0f;
        pool.web_anchor_z[pool.resolve_dense(h_eel)] = sim.fields().sea_level_z() - 18.0f;

        sim.step();
        CC_CHECK(sim.world_effects().count() >= 3U);
        CC_CHECK_EQ(sim.world_effects().ink_count(), 1U);

        const uint64_t hash_save = sim.compute_state_hash();
        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        if (loaded) {
            CC_CHECK_EQ(loaded->world_effects().count(), sim.world_effects().count());
            CC_CHECK_EQ(loaded->world_effects().ink_count(), 1U);
            CC_CHECK_EQ(loaded->compute_state_hash(), hash_save);

            sim.step_n(30);
            loaded->step_n(30);
            CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
        }
    }
}

void test_milestone_c_world_objects_carrying_and_tides_persistence() {
    // 1. .ccgenome round-trip preserves PhysiologyTraits::oviparity exact float value.
    {
        cc::GenomeFileData gd{};
        gd.species_id = 77U;
        gd.generation = 4U;
        gd.name = "OviparousScavenger";
        gd.genome.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        gd.genome.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        gd.genome.traits.oviparity = 0.8765f;
        gd.genome.brain = cc::make_archetype_brain(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));

        const auto bytes = cc::serialize_genome(gd);
        cc::GenomeFileData out{};
        std::string err;
        CC_CHECK(cc::deserialize_genome(bytes.data(), bytes.size(), out, &err));
        CC_CHECK_NEAR(out.genome.traits.oviparity, 0.8765f, 1e-6f);
    }

    // 2. Full .ccworld round-trip with Carcass, incubating Egg (with Genome), FoodCache,
    //    active LatchType::CarryObject carrier, and non-zero tidal phase -> exact bitwise continuation!
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Bounded;
        cfg.map_preset = cc::MapPreset::Archipelago;
        cfg.seed = 20261229ULL;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 2;
        cfg.max_entities = 64;
        cfg.initial_entities = 0;
        cfg.abiogenesis_floor = 0;
        cfg.enable_micro_fauna = false;
        cfg.enable_world_objects = true;
        cfg.max_world_objects = 128;
        cfg.sea_level = 0.40f;
        cfg.terrain_height_scale = 80.0f;
        cfg.tide_amplitude = 2.4f;
        cfg.tide_period_ticks = 240ULL;
        cfg.egg_incubation_ticks = 120U;
        cfg.carcass_decay_rate = 0.10f;
        cfg.dt = 1.0f / 60.0f;

        cc::Simulation sim(cfg);

        // Find a dry interior coastal point so entities sit on passable land.
        float lx = 256.0f, ly = 256.0f;
        for (uint32_t y = 6; y + 6 < sim.fields().height(); ++y) {
            for (uint32_t x = 6; x + 6 < sim.fields().width(); ++x) {
                const float wx = (static_cast<float>(x) + 0.5f) * sim.fields().cell_width();
                const float wy = (static_cast<float>(y) + 0.5f) * sim.fields().cell_height();
                if (!sim.fields().is_rock_at(wx, wy) && sim.fields().sample_water_depth(wx, wy) < -5.0f) {
                    lx = wx;
                    ly = wy;
                    break;
                }
            }
        }
        const float lz = sim.fields().sample_height(lx, ly) + 3.0f;

        cc::EntitySpawnDesc carrier{};
        carrier.x = lx;
        carrier.y = ly;
        carrier.z = lz;
        carrier.yaw = 0.0f;
        carrier.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        carrier.use_blueprint = true;
        carrier.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        carrier.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        carrier.traits.oviparity = 0.88f;
        carrier.initial_energy_ratio = 0.95f;
        const cc::EntityHandle h_carrier = sim.spawn_entity(carrier);
        CC_CHECK(h_carrier.is_valid());

        // Spawn a Carcass right in front of carrier's Grip so it gets picked up!
        cc::WorldObjectDesc carc{};
        carc.kind = cc::ObjectKind::Carcass;
        carc.x = lx + 4.0f;
        carc.y = ly;
        carc.z = lz;
        carc.radius = 2.0f;
        carc.biomass = 0.65f;
        carc.energy = 50.0f;
        carc.species_id = 1U;
        carc.max_age_ticks = 3600U;
        const cc::WorldObjectHandle h_carc = sim.world_objects_mut().spawn(carc, nullptr);
        CC_CHECK(h_carc.is_valid());

        // Spawn an Egg with full Genome nearby.
        cc::WorldObjectDesc egg{};
        egg.kind = cc::ObjectKind::Egg;
        egg.x = lx - 12.0f;
        egg.y = ly;
        egg.z = sim.fields().sample_height(lx - 12.0f, ly) + 2.0f;
        egg.radius = 1.8f;
        egg.biomass = 0.30f;
        egg.energy = 30.0f;
        egg.species_id = sim.entities().species_id[0];
        egg.family_id = sim.entities().family_id[0];
        egg.parent_handle = h_carrier;
        egg.max_age_ticks = 400U;
        cc::Genome egg_g = sim.extract_genome(0U);
        egg_g.traits.oviparity = 0.91f;
        const cc::WorldObjectHandle h_egg = sim.world_objects_mut().spawn(egg, &egg_g);
        CC_CHECK(h_egg.is_valid());

        // Spawn a FoodCache nearby.
        cc::WorldObjectDesc fc{};
        fc.kind = cc::ObjectKind::FoodCache;
        fc.x = lx;
        fc.y = ly + 14.0f;
        fc.z = sim.fields().sample_height(lx, ly + 14.0f) + 1.5f;
        fc.radius = 1.8f;
        fc.biomass = 0.40f;
        fc.energy = 28.0f;
        fc.species_id = sim.entities().species_id[0];
        fc.max_age_ticks = 4800U;
        const cc::WorldObjectHandle h_fc = sim.world_objects_mut().spawn(fc, nullptr);
        CC_CHECK(h_fc.is_valid());

        sim.world_objects_mut().rebuild_spatial_grid(sim.config());

        const uint32_t ci = sim.entities().resolve_dense(h_carrier);
        sim.entities_mut().actuators[ci].carry = 0.95f;
        sim.entities_mut().actuators[ci].gait_drive = 0.40f;

        // Step 25 ticks -> carrier picks up Carcass, Egg incubates partially, Tide shifts strongly!
        sim.step_n(25);
        const uint32_t ci2 = sim.entities().resolve_dense(h_carrier);
        CC_CHECK(sim.entities().latch_type[ci2] == cc::LatchType::CarryObject);
        CC_CHECK(sim.entities().carried_object_handle[ci2] == h_carc);
        CC_CHECK(std::abs(sim.fields().cycle_state().tide_offset_z) > 0.5f);
        const uint32_t egg_d = sim.world_objects().resolve_dense(h_egg);
        CC_CHECK(egg_d != cc::WorldObjectHandle::kInvalidSlot);
        if (egg_d != cc::WorldObjectHandle::kInvalidSlot) {
            CC_CHECK(sim.world_objects().incubation_progress[egg_d] > 0.15f);
            CC_CHECK(sim.world_objects().incubation_progress[egg_d] < 1.0f);
        }

        const uint64_t hash_save = sim.compute_state_hash();
        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        if (loaded) {
            CC_CHECK_EQ(loaded->compute_state_hash(), hash_save);
            CC_CHECK_EQ(loaded->world_objects().count(), sim.world_objects().count());
            CC_CHECK_NEAR(loaded->fields().effective_sea_level_z(), sim.fields().effective_sea_level_z(), 1e-6f);
            CC_CHECK_NEAR(loaded->fields().cycle_state().tide_phase, sim.fields().cycle_state().tide_phase, 1e-6f);
            CC_CHECK_NEAR(loaded->fields().cycle_state().tide_offset_z, sim.fields().cycle_state().tide_offset_z, 1e-6f);
            const uint32_t lci = loaded->entities().resolve_dense(h_carrier);
            CC_CHECK(loaded->entities().latch_type[lci] == cc::LatchType::CarryObject);
            CC_CHECK(loaded->entities().carried_object_handle[lci] == h_carc);
            const uint32_t legg_d = loaded->world_objects().resolve_dense(h_egg);
            CC_CHECK(legg_d != cc::WorldObjectHandle::kInvalidSlot);
            if (legg_d != cc::WorldObjectHandle::kInvalidSlot) {
                CC_CHECK_NEAR(loaded->world_objects().egg_genome[legg_d].traits.oviparity, 0.91f, 1e-6f);
            }

            // Step BOTH 120 more ticks (across Egg hatching, Carcass decay & carrying, tidal rise & fall)!
            sim.step_n(120);
            loaded->step_n(120);
            CC_CHECK(sim.compute_stats().total_eggs_hatched >= 1ULL);
            CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
        }

        // 3. Adversarial Section 9 (.ccworld WorldObjectPool & CarryObject link) fuzzing!
        //    Recompute valid outer FNV-1a checksum so the inner Section 9 validator MUST reject each corruption.
        auto recompute_ccworld_checksum = [](std::vector<uint8_t>& buf) {
            if (buf.size() < 32U) return;
            uint64_t h = 14695981039346656037ULL;
            for (size_t k = 32U; k < buf.size(); ++k) {
                h ^= static_cast<uint64_t>(buf[k]);
                h *= 1099511628211ULL;
            }
            const uint64_t plen = static_cast<uint64_t>(buf.size() - 32U);
            for (int b = 0; b < 8; ++b) {
                buf[16 + b] = static_cast<uint8_t>((plen >> (b * 8)) & 0xFFU);
                buf[24 + b] = static_cast<uint8_t>((h >> (b * 8)) & 0xFFU);
            }
        };

        // 3a. Truncated Section 9 payload (valid recomputed header length & checksum).
        {
            auto trunc = bytes;
            trunc.resize(trunc.size() - 17U);
            recompute_ccworld_checksum(trunc);
            std::string ferr;
            CC_CHECK(cc::deserialize_world(trunc.data(), trunc.size(), &ferr) == nullptr);
        }

        // 3b. Construct a minimal deterministic world with 1 Egg + 1 Carcass (carried) so we can locate
        //     Section 9 fields precisely via unique sentinel values and test targeted corruptions.
        {
            cc::WorldConfig scfg{};
            scfg.world_width = 256.0f;
            scfg.world_height = 256.0f;
            scfg.grid_width = 8;
            scfg.grid_height = 8;
            scfg.max_entities = 8;
            scfg.initial_entities = 0;
            scfg.enable_micro_fauna = false;
            scfg.enable_world_objects = true;
            scfg.max_world_objects = 8;
            scfg.rock_threshold = 2.0f;
            scfg.sea_level = 0.0f;
            scfg.num_threads = 1;
            cc::Simulation s(scfg);

            cc::EntitySpawnDesc fcarrier{};
            fcarrier.x = 128.0f;
            fcarrier.y = 128.0f;
            fcarrier.z = s.fields().sample_height(128.0f, 128.0f) + 3.0f;
            fcarrier.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
            fcarrier.use_blueprint = true;
            fcarrier.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
            fcarrier.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
            const auto hc = s.spawn_entity(fcarrier);
            CC_CHECK(hc.is_valid());

            cc::WorldObjectDesc obj1{};
            obj1.kind = cc::ObjectKind::Carcass;
            obj1.x = 129.0f;
            obj1.y = 128.0f;
            obj1.z = fcarrier.z;
            obj1.radius = 2.25f;
            obj1.biomass = 0.625f;
            obj1.energy = 11.5f;
            obj1.species_id = 0x55AA1234U;
            obj1.max_age_ticks = 1234U;
            const auto ho1 = s.world_objects_mut().spawn(obj1, nullptr);
            CC_CHECK(ho1.is_valid());

            // Pick up obj1 so entity <-> object carry bijection is active.
            s.entities_mut().actuators[s.entities().resolve_dense(hc)].carry = 1.0f;
            s.step_n(2);
            CC_CHECK(s.entities().latch_type[s.entities().resolve_dense(hc)] == cc::LatchType::CarryObject);

            const auto base_b = cc::serialize_world(s);
            std::string ferr;
            CC_CHECK(cc::deserialize_world(base_b.data(), base_b.size(), &ferr) != nullptr);

            // Locate Section 9 Carcass entry by its unique species_id sentinel 0x55AA1234U:
            // Layout of entry: id(8), kind(1), x(4), y(4), z(4), vx(4), vy(4), vz(4),
            // radius(4), biomass(4), energy(4), cr(4), cg(4), cb(4), species_id(4) -> offset 57 from entry start.
            const uint32_t sp_needle = 0x55AA1234U;
            size_t sp_off = 0U;
            for (size_t off = 32U; off + 4U <= base_b.size(); ++off) {
                if (std::memcmp(base_b.data() + off, &sp_needle, 4U) == 0) {
                    sp_off = off;
                    break;
                }
            }
            CC_CHECK(sp_off >= 89U);
            if (sp_off >= 89U) {
                const size_t entry_start = sp_off - 57U;
                const size_t kind_off = entry_start + 8U;
                const size_t bio_off = entry_start + 37U;
                const size_t flags_off = entry_start + 115U;
                CC_CHECK_EQ(flags_off + 1U, base_b.size());

                // Corrupt kind = 99 (>= kObjectKindCount).
                {
                    auto bad = base_b;
                    bad[kind_off] = 99U;
                    recompute_ccworld_checksum(bad);
                    CC_CHECK(cc::deserialize_world(bad.data(), bad.size(), &ferr) == nullptr);
                }
                // Corrupt negative biomass = -1.0f.
                {
                    auto bad = base_b;
                    const float neg = -1.0f;
                    std::memcpy(bad.data() + bio_off, &neg, 4U);
                    recompute_ccworld_checksum(bad);
                    CC_CHECK(cc::deserialize_world(bad.data(), bad.size(), &ferr) == nullptr);
                }
                // Corrupt unknown upper flag bits (0x80).
                {
                    auto bad = base_b;
                    bad[flags_off] = static_cast<uint8_t>(bad[flags_off] | 0x80U);
                    recompute_ccworld_checksum(bad);
                    CC_CHECK(cc::deserialize_world(bad.data(), bad.size(), &ferr) == nullptr);
                }
                // Corrupt Egg kind without kWorldObjectFlagHasGenome.
                {
                    auto bad = base_b;
                    bad[kind_off] = static_cast<uint8_t>(cc::ObjectKind::Egg);
                    bad[flags_off] = static_cast<uint8_t>(bad[flags_off] & ~cc::kWorldObjectFlagHasGenome);
                    recompute_ccworld_checksum(bad);
                    CC_CHECK(cc::deserialize_world(bad.data(), bad.size(), &ferr) == nullptr);
                }
                // Break CarryObject bijection (clear kWorldObjectFlagCarried while entity still carries it).
                {
                    auto bad = base_b;
                    bad[flags_off] = static_cast<uint8_t>(bad[flags_off] & ~cc::kWorldObjectFlagCarried);
                    recompute_ccworld_checksum(bad);
                    CC_CHECK(cc::deserialize_world(bad.data(), bad.size(), &ferr) == nullptr);
                }
            }
        }
    }
}

void test_terrain_sculpt_over_carrying_entity_and_world_objects_persistence() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Bounded;
    cfg.map_preset = cc::MapPreset::RiverDelta;
    cfg.seed = 20261230ULL;
    cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
    cfg.num_threads = 2;
    cfg.max_entities = 32;
    cfg.initial_entities = 0;
    cfg.abiogenesis_floor = 0;
    cfg.enable_micro_fauna = false;
    cfg.enable_world_objects = true;
    cfg.max_world_objects = 64;
    cfg.sea_level = 0.0f;
    cfg.terrain_height_scale = 80.0f;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 0.90f;
    cfg.carcass_decay_rate = 0.05f;
    cfg.egg_incubation_ticks = 200U;
    cfg.dt = 1.0f / 60.0f;

    cc::Simulation sim(cfg);

    // Flatten the three test sites to low open ground before spawning so rock/non-rock
    // brush transitions are guaranteed deterministic and clean.
    const float c1x = 160.0f;
    const float c1y = 160.0f;
    const float c2x = 360.0f;
    const float c2y = 360.0f;
    const float fcx = 360.0f;
    const float fcy = 160.0f;
    (void)sim.apply_terrain_sculpt_brush(c1x, c1y, 56.0f, -80.0f);
    (void)sim.apply_terrain_sculpt_brush(c2x, c2y, 56.0f, -80.0f);
    (void)sim.apply_terrain_sculpt_brush(fcx, fcy, 56.0f, -80.0f);

    auto spawn_carrier = [&](float x, float y) -> cc::EntityHandle {
        cc::EntitySpawnDesc desc{};
        desc.x = x;
        desc.y = y;
        desc.z = sim.fields().sample_height(x, y) + 3.0f;
        desc.yaw = 0.0f;
        desc.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        desc.use_blueprint = true;
        desc.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        desc.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        desc.initial_energy_ratio = 0.95f;
        return sim.spawn_entity(desc);
    };

    const cc::EntityHandle h_c1 = spawn_carrier(c1x, c1y);
    const cc::EntityHandle h_c2 = spawn_carrier(c2x, c2y);
    CC_CHECK(h_c1.is_valid());
    CC_CHECK(h_c2.is_valid());

    // Carcass #1 right in front of carrier #1's Grip.
    cc::WorldObjectDesc carc1{};
    carc1.kind = cc::ObjectKind::Carcass;
    carc1.x = c1x + 4.0f;
    carc1.y = c1y;
    carc1.z = sim.fields().sample_height(c1x + 4.0f, c1y) + 2.0f;
    carc1.radius = 2.0f;
    carc1.biomass = 0.60f;
    carc1.energy = 40.0f;
    carc1.max_age_ticks = 3600U;
    const cc::WorldObjectHandle h_carc1 = sim.world_objects_mut().spawn(carc1, nullptr);
    CC_CHECK(h_carc1.is_valid());

    // Uncarried Egg sitting inside carrier #1's future rock-brush footprint.
    cc::WorldObjectDesc egg{};
    egg.kind = cc::ObjectKind::Egg;
    egg.x = c1x - 8.0f;
    egg.y = c1y + 6.0f;
    egg.z = sim.fields().sample_height(egg.x, egg.y) + 1.5f;
    egg.radius = 1.8f;
    egg.biomass = 0.30f;
    egg.energy = 24.0f;
    egg.max_age_ticks = 600U;
    const cc::Genome eg = sim.extract_genome(sim.entities().resolve_dense(h_c1));
    const cc::WorldObjectHandle h_egg = sim.world_objects_mut().spawn(egg, &eg);
    CC_CHECK(h_egg.is_valid());

    // Carcass #2 right in front of carrier #2's Grip.
    cc::WorldObjectDesc carc2{};
    carc2.kind = cc::ObjectKind::Carcass;
    carc2.x = c2x + 4.0f;
    carc2.y = c2y;
    carc2.z = sim.fields().sample_height(c2x + 4.0f, c2y) + 2.0f;
    carc2.radius = 2.0f;
    carc2.biomass = 0.55f;
    carc2.energy = 35.0f;
    carc2.max_age_ticks = 3600U;
    const cc::WorldObjectHandle h_carc2 = sim.world_objects_mut().spawn(carc2, nullptr);
    CC_CHECK(h_carc2.is_valid());

    // Uncarried FoodCache sitting in a separate non-rock raise zone.
    cc::WorldObjectDesc fc{};
    fc.kind = cc::ObjectKind::FoodCache;
    fc.x = 360.0f;
    fc.y = 160.0f;
    fc.z = sim.fields().sample_height(fc.x, fc.y) + 1.2f;
    fc.radius = 2.0f;
    fc.biomass = 0.45f;
    fc.energy = 20.0f;
    fc.max_age_ticks = 4800U;
    const cc::WorldObjectHandle h_fc = sim.world_objects_mut().spawn(fc, nullptr);
    CC_CHECK(h_fc.is_valid());

    sim.world_objects_mut().rebuild_spatial_grid(sim.config());

    // Step briefly so both carriers actively grip their respective Carcasses.
    sim.entities_mut().actuators[sim.entities().resolve_dense(h_c1)].carry = 1.0f;
    sim.entities_mut().actuators[sim.entities().resolve_dense(h_c2)].carry = 1.0f;
    sim.step_n(3);

    const uint32_t d1 = sim.entities().resolve_dense(h_c1);
    const uint32_t d2 = sim.entities().resolve_dense(h_c2);
    CC_CHECK(sim.entities().latch_type[d1] == cc::LatchType::CarryObject);
    CC_CHECK(sim.entities().carried_object_handle[d1] == h_carc1);
    CC_CHECK(sim.entities().latch_type[d2] == cc::LatchType::CarryObject);
    CC_CHECK(sim.entities().carried_object_handle[d2] == h_carc2);

    const float orig_c1x = sim.entities().x[d1];
    const float orig_c1y = sim.entities().y[d1];

    // 2. Sculpt rock directly onto carrier #1 + uncarried Egg!
    const uint32_t rock_mod = sim.apply_rock_brush(orig_c1x, orig_c1y, 40.0f, true);
    CC_CHECK(rock_mod > 0U);
    CC_CHECK(sim.fields().is_rock_at(orig_c1x, orig_c1y));

    // Carrier #1 must have been relocated out of rock and cleanly released Carcass #1.
    const uint32_t d1_after = sim.entities().resolve_dense(h_c1);
    CC_CHECK(!sim.fields().is_rock_at(sim.entities().x[d1_after], sim.entities().y[d1_after]));
    CC_CHECK(sim.entities().latch_type[d1_after] == cc::LatchType::None);
    CC_CHECK(!sim.entities().carried_object_handle[d1_after].is_valid());

    // Released Carcass #1 must be uncarried, relocated out of rock, above terrain, and spatially indexed.
    const uint32_t o_carc1 = sim.world_objects().resolve_dense(h_carc1);
    CC_CHECK(o_carc1 != cc::WorldObjectHandle::kInvalidSlot);
    if (o_carc1 != cc::WorldObjectHandle::kInvalidSlot) {
        const float ox = sim.world_objects().x[o_carc1];
        const float oy = sim.world_objects().y[o_carc1];
        const float oz = sim.world_objects().z[o_carc1];
        const float orad = sim.world_objects().radius[o_carc1];
        CC_CHECK((sim.world_objects().flags[o_carc1] & cc::kWorldObjectFlagCarried) == 0U);
        CC_CHECK(!sim.world_objects().carrier_handle[o_carc1].is_valid());
        CC_CHECK(!sim.fields().is_rock_at(ox, oy));
        CC_CHECK(oz >= sim.fields().sample_height(ox, oy) + orad * 0.55f - 1e-4f);
        const auto q = sim.world_objects().find_nearest(
            ox, oy, oz, 0.0f, 8.0f, static_cast<uint8_t>(1U << static_cast<uint8_t>(cc::ObjectKind::Carcass)),
            true, sim.config()
        );
        CC_CHECK_EQ(q.index, o_carc1);
    }

    // Uncarried Egg must also be relocated out of rock, above terrain, and spatially indexed.
    const uint32_t o_egg = sim.world_objects().resolve_dense(h_egg);
    CC_CHECK(o_egg != cc::WorldObjectHandle::kInvalidSlot);
    if (o_egg != cc::WorldObjectHandle::kInvalidSlot) {
        const float ex = sim.world_objects().x[o_egg];
        const float ey = sim.world_objects().y[o_egg];
        const float ez = sim.world_objects().z[o_egg];
        const float erad = sim.world_objects().radius[o_egg];
        CC_CHECK(!sim.fields().is_rock_at(ex, ey));
        CC_CHECK(ez >= sim.fields().sample_height(ex, ey) + erad * 0.55f - 1e-4f);
        const auto q = sim.world_objects().find_nearest(
            ex, ey, ez, 0.0f, 8.0f, static_cast<uint8_t>(1U << static_cast<uint8_t>(cc::ObjectKind::Egg)),
            true, sim.config()
        );
        CC_CHECK_EQ(q.index, o_egg);
    }

    // 3. Raise non-rock terrain beneath carrier #2 (stays carrying!) and beneath uncarried FoodCache.
    const uint32_t raise_c2 = sim.apply_terrain_sculpt_brush(
        sim.entities().x[d2], sim.entities().y[d2], 32.0f, 12.0f
    );
    CC_CHECK(raise_c2 > 0U);
    CC_CHECK(!sim.fields().is_rock_at(sim.entities().x[d2], sim.entities().y[d2]));
    CC_CHECK(sim.entities().latch_type[d2] == cc::LatchType::CarryObject);
    CC_CHECK(sim.entities().carried_object_handle[d2] == h_carc2);
    const uint32_t o_carc2 = sim.world_objects().resolve_dense(h_carc2);
    CC_CHECK(o_carc2 != cc::WorldObjectHandle::kInvalidSlot);
    if (o_carc2 != cc::WorldObjectHandle::kInvalidSlot) {
        const float min_c2z = sim.fields().sample_height(sim.world_objects().x[o_carc2], sim.world_objects().y[o_carc2]) +
                              sim.world_objects().radius[o_carc2] * 0.55f;
        CC_CHECK(sim.world_objects().z[o_carc2] >= min_c2z - 1e-4f);
        CC_CHECK_NEAR(sim.entities().latch_anchor_z[d2], sim.world_objects().z[o_carc2], 1e-4f);
    }

    const uint32_t o_fc0 = sim.world_objects().resolve_dense(h_fc);
    const float fc_z_before = sim.world_objects().z[o_fc0];
    const uint32_t raise_fc = sim.apply_terrain_sculpt_brush(fc.x, fc.y, 32.0f, 14.0f);
    CC_CHECK(raise_fc > 0U);
    const float fc_terr_after = sim.fields().sample_height(sim.world_objects().x[o_fc0], sim.world_objects().y[o_fc0]);
    CC_CHECK(sim.world_objects().z[o_fc0] > fc_z_before + 5.0f);
    CC_CHECK(sim.world_objects().z[o_fc0] >= fc_terr_after + sim.world_objects().radius[o_fc0] * 0.55f - 1e-4f);

    // 4. Immediate .ccworld serialization/deserialization round-trip MUST succeed and continue bitwise identically!
    const uint64_t hash_before = sim.compute_state_hash();
    const auto bytes = cc::serialize_world(sim);
    std::string err;
    auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
    CC_CHECK(loaded != nullptr);
    if (loaded) {
        CC_CHECK_EQ(loaded->compute_state_hash(), hash_before);
        sim.step_n(30);
        loaded->step_n(30);
        CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
    }
}

void test_terrain_sculpt_toroidal_seam_adjacent_and_overflying_carrier_persistence() {
    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32; // cell = 16x16
    cfg.grid_height = 32;
    cfg.spatial_cell_size = 32.0f;
    cfg.topology = cc::Topology::Toroidal;
    cfg.map_preset = cc::MapPreset::RiverDelta;
    cfg.seed = 20261232ULL;
    cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
    cfg.num_threads = 2;
    cfg.max_entities = 32;
    cfg.initial_entities = 0;
    cfg.abiogenesis_floor = 0;
    cfg.enable_micro_fauna = false;
    cfg.enable_world_objects = true;
    cfg.max_world_objects = 64;
    cfg.sea_level = 0.0f;
    cfg.terrain_height_scale = 40.0f;
    cfg.erosion_droplets = 0;
    cfg.rock_threshold = 0.90f;
    cfg.carcass_decay_rate = 0.04f;
    cfg.egg_incubation_ticks = 400U;
    cfg.dt = 1.0f / 60.0f;

    cc::Simulation sim(cfg);
    // Flatten three sites: (A) near toroidal X=0 seam, (B) adjacent-wall site, (C) overflying site.
    (void)sim.apply_terrain_sculpt_brush(4.0f, 128.0f, 64.0f, -40.0f);
    (void)sim.apply_terrain_sculpt_brush(256.0f, 256.0f, 64.0f, -40.0f);
    (void)sim.apply_terrain_sculpt_brush(256.0f, 400.0f, 64.0f, -40.0f);

    auto spawn_carrier = [&](float x, float y, float z_off) -> cc::EntityHandle {
        cc::EntitySpawnDesc desc{};
        desc.x = x;
        desc.y = y;
        desc.z = sim.fields().sample_height(x, y) + z_off;
        desc.yaw = 0.0f;
        desc.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        desc.use_blueprint = true;
        desc.blueprint = cc::make_archetype_blueprint(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        desc.traits = cc::make_archetype_traits(static_cast<uint32_t>(cc::ArchetypeKind::ArmoredScavenger));
        desc.initial_energy_ratio = 0.95f;
        return sim.spawn_entity(desc);
    };

    const cc::EntityHandle h_seam = spawn_carrier(4.0f, 128.0f, 3.0f);
    const cc::EntityHandle h_adj = spawn_carrier(246.0f, 264.0f, 3.0f);
    // With terrain_height_scale=40, max_world_z=64 and max_rock+kRockBarrierHeight=50 -> z=60 is cleanly overflying!
    const cc::EntityHandle h_fly = spawn_carrier(256.0f, 400.0f, 60.0f);
    CC_CHECK(h_seam.is_valid() && h_adj.is_valid() && h_fly.is_valid());

    auto spawn_carc = [&](float x, float y, float z) -> cc::WorldObjectHandle {
        cc::WorldObjectDesc d{};
        d.kind = cc::ObjectKind::Carcass;
        d.x = x;
        d.y = y;
        d.z = z;
        d.radius = 2.0f;
        d.biomass = 0.50f;
        d.energy = 30.0f;
        d.max_age_ticks = 3600U;
        return sim.world_objects_mut().spawn(d, nullptr);
    };

    const cc::WorldObjectHandle h_o_seam = spawn_carc(8.0f, 128.0f, sim.fields().sample_height(8.0f, 128.0f) + 2.0f);
    const cc::WorldObjectHandle h_o_adj = spawn_carc(250.0f, 264.0f, sim.fields().sample_height(250.0f, 264.0f) + 2.0f);
    const cc::WorldObjectHandle h_o_fly = spawn_carc(260.0f, 400.0f, 60.0f);
    CC_CHECK(h_o_seam.is_valid() && h_o_adj.is_valid() && h_o_fly.is_valid());
    sim.world_objects_mut().rebuild_spatial_grid(sim.config());

    sim.entities_mut().actuators[sim.entities().resolve_dense(h_seam)].carry = 1.0f;
    sim.entities_mut().actuators[sim.entities().resolve_dense(h_adj)].carry = 1.0f;
    sim.entities_mut().actuators[sim.entities().resolve_dense(h_fly)].carry = 1.0f;
    sim.step_n(2);

    const uint32_t d_seam = sim.entities().resolve_dense(h_seam);
    const uint32_t d_adj = sim.entities().resolve_dense(h_adj);
    const uint32_t d_fly = sim.entities().resolve_dense(h_fly);
    CC_CHECK(sim.entities().latch_type[d_seam] == cc::LatchType::CarryObject);
    CC_CHECK(sim.entities().latch_type[d_adj] == cc::LatchType::CarryObject);
    CC_CHECK(sim.entities().latch_type[d_fly] == cc::LatchType::CarryObject);

    // Position adjacent carrier on open ground (x=232, y=264 -> cell 14,16) while its carried object
    // sits at the center of cell (17,16) (x=280, y=264) which will be sculpted into rock.
    sim.entities_mut().x[d_adj] = 232.0f;
    sim.entities_mut().y[d_adj] = 264.0f;
    const uint32_t o_adj_pre = sim.world_objects().resolve_dense(h_o_adj);
    sim.world_objects_mut().x[o_adj_pre] = 280.0f;
    sim.world_objects_mut().y[o_adj_pre] = 264.0f;
    sim.world_objects_mut().z[o_adj_pre] = sim.fields().sample_height(280.0f, 264.0f) + 2.0f;

    // Keep overflying carrier + carried object safely below max_world_z (64) and above max rock + kRockBarrierHeight (50).
    const uint32_t o_fly_pre = sim.world_objects().resolve_dense(h_o_fly);
    sim.entities_mut().z[d_fly] = 60.0f;
    sim.entities_mut().vz[d_fly] = 0.0f;
    sim.world_objects_mut().z[o_fly_pre] = 60.0f;

    // (A) Sculpt rock across the toroidal X=0 / X=512 wrap seam.
    CC_CHECK(sim.apply_rock_brush(2.0f, 128.0f, 36.0f, true) > 0U);
    CC_CHECK(sim.fields().is_rock_at(2.0f, 128.0f));
    CC_CHECK(sim.fields().is_rock_at(510.0f, 128.0f));
    CC_CHECK(!sim.fields().is_rock_at(sim.entities().x[d_seam], sim.entities().y[d_seam]));
    CC_CHECK(sim.entities().latch_type[d_seam] == cc::LatchType::None);
    CC_CHECK(!sim.entities().carried_object_handle[d_seam].is_valid());
    const uint32_t o_seam_post = sim.world_objects().resolve_dense(h_o_seam);
    CC_CHECK(o_seam_post != cc::WorldObjectHandle::kInvalidSlot);
    if (o_seam_post != cc::WorldObjectHandle::kInvalidSlot) {
        CC_CHECK(!sim.fields().is_rock_at(sim.world_objects().x[o_seam_post], sim.world_objects().y[o_seam_post]));
        CC_CHECK((sim.world_objects().flags[o_seam_post] & cc::kWorldObjectFlagCarried) == 0U);
    }

    // (B) Sculpt rock ONLY onto the carried object at cell (17,16) center (280, 264); carrier at (232, 264) stays open.
    CC_CHECK(sim.apply_rock_brush(280.0f, 264.0f, 16.0f, true) > 0U);
    CC_CHECK(!sim.fields().is_rock_at(232.0f, 264.0f));
    CC_CHECK(sim.fields().is_rock_at(280.0f, 264.0f));
    CC_CHECK(sim.entities().latch_type[d_adj] == cc::LatchType::None);
    CC_CHECK(!sim.entities().carried_object_handle[d_adj].is_valid());
    const uint32_t o_adj_post = sim.world_objects().resolve_dense(h_o_adj);
    CC_CHECK(o_adj_post != cc::WorldObjectHandle::kInvalidSlot);
    if (o_adj_post != cc::WorldObjectHandle::kInvalidSlot) {
        CC_CHECK((sim.world_objects().flags[o_adj_post] & cc::kWorldObjectFlagCarried) == 0U);
        CC_CHECK(!sim.fields().is_rock_at(sim.world_objects().x[o_adj_post], sim.world_objects().y[o_adj_post]));
    }

    // (C) Sculpt rock directly underneath overflying carrier -> must stay carrying undisturbed!
    CC_CHECK(sim.apply_rock_brush(256.0f, 400.0f, 36.0f, true) > 0U);
    CC_CHECK(sim.fields().is_rock_at(256.0f, 400.0f));
    CC_CHECK(sim.entities().latch_type[d_fly] == cc::LatchType::CarryObject);
    CC_CHECK(sim.entities().carried_object_handle[d_fly] == h_o_fly);

    // Immediate .ccworld round-trip & bitwise continuation must succeed across all 3 scenarios!
    const uint64_t hash0 = sim.compute_state_hash();
    const auto bytes = cc::serialize_world(sim);
    std::string err;
    auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
    CC_CHECK(loaded != nullptr);
    if (loaded) {
        CC_CHECK_EQ(loaded->compute_state_hash(), hash0);
        sim.step_n(20);
        loaded->step_n(20);
        CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
    }
}

void test_milestone_d_courtship_traits_scores_and_counters_persistence() {
    // 1. .ccgenome round-trip preserves all 4 mate-selection traits bit-for-bit.
    {
        cc::GenomeFileData gd{};
        gd.species_id = 91U;
        gd.generation = 4U;
        gd.name = "courtship_singer";
        gd.genome = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::SkyGlider));
        gd.genome.traits.mate_pref_ornament = 0.81f;
        gd.genome.traits.mate_pref_song = 0.67f;
        gd.genome.traits.mate_pref_dominance = 0.23f;
        gd.genome.traits.mate_selectivity = 0.59f;
        cc::sanitize_genome(gd.genome);

        const auto bytes = cc::serialize_genome(gd);
        cc::GenomeFileData out{};
        std::string err;
        CC_CHECK(cc::deserialize_genome(bytes.data(), bytes.size(), out, &err));
        CC_CHECK_NEAR(out.genome.traits.mate_pref_ornament, 0.81f, 1e-6f);
        CC_CHECK_NEAR(out.genome.traits.mate_pref_song, 0.67f, 1e-6f);
        CC_CHECK_NEAR(out.genome.traits.mate_pref_dominance, 0.23f, 1e-6f);
        CC_CHECK_NEAR(out.genome.traits.mate_selectivity, 0.59f, 1e-6f);
    }

    // 2. .ccworld round-trip preserves courtship_display_score, courtship_song_score,
    //    total_courtship_matings, total_symbiotic_cleanings, total_cultural_imitations,
    //    and bitwise continuation!
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.spatial_cell_size = 32.0f;
        cfg.topology = cc::Topology::Toroidal;
        cfg.seed = 445566ULL;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 2;
        cfg.max_entities = 128;
        cfg.initial_entities = 0;
        cfg.enable_social = true;
        cfg.social_radius = 120.0f;
        cfg.sea_level = 0.0f;
        cfg.terrain_height_scale = 8.0f;
        cfg.erosion_droplets = 0;
        cfg.rock_threshold = 2.0f;
        cfg.repro_min_age_ticks = 0;
        cfg.sexual_energy_cost_scale = 0.5f;
        cfg.dt = 1.0f / 60.0f;

        cc::Simulation sim(cfg);
        cc::Genome g_hop = cc::make_archetype_genome(static_cast<uint32_t>(cc::ArchetypeKind::SaltatorialHopper));
        g_hop.traits.oviparity = 0.1f;

        cc::EntitySpawnDesc d1{};
        d1.x = 250.0f;
        d1.y = 250.0f;
        d1.z = sim.fields().sample_height(250.0f, 250.0f) + 5.0f;
        d1.species_id = 1U;
        d1.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);
        d1.use_blueprint = true;
        d1.blueprint = g_hop.blueprint;
        d1.use_brain = true;
        d1.brain = g_hop.brain;
        d1.traits = g_hop.traits;
        d1.traits.mate_selectivity = 0.45f;
        d1.traits.mate_pref_song = 0.85f;
        d1.sex = cc::BiologicalSex::Female;
        d1.initial_energy_ratio = 0.95f;
        const auto hf = sim.spawn_entity(d1);

        cc::EntitySpawnDesc d2 = d1;
        d2.x = 253.0f;
        d2.traits.mate_selectivity = 0.05f;
        d2.sex = cc::BiologicalSex::Male;
        const auto hm = sim.spawn_entity(d2);

        const uint32_t im0 = sim.entities().resolve_dense(hm);
        const uint32_t if0 = sim.entities().resolve_dense(hf);
        sim.entities_mut().actuators[im0].vocal = 1.0f;
        sim.entities_mut().actuators[im0].court = 1.0f;
        sim.entities_mut().actuators[im0].display = 1.0f;
        sim.entities_mut().actuators[im0].color_glow = 1.0f;
        sim.entities_mut().actuators[im0].want_reproduce_sexual = true;
        sim.entities_mut().actuators[if0].want_reproduce_sexual = true;
        sim.step_n(2);

        const uint32_t im1 = sim.entities().resolve_dense(hm);
        CC_CHECK(sim.entities().courtship_song_score[im1] > 0.5f);
        CC_CHECK(sim.entities().courtship_display_score[im1] > 0.5f);
        const cc::SimStats st0 = sim.compute_stats();
        CC_CHECK(st0.total_courtship_matings >= 1ULL);

        const uint64_t h0 = sim.compute_state_hash();
        const auto bytes = cc::serialize_world(sim);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        if (loaded) {
            CC_CHECK_EQ(loaded->compute_state_hash(), h0);
            const cc::SimStats st_load = loaded->compute_stats();
            CC_CHECK_EQ(st_load.total_courtship_matings, st0.total_courtship_matings);
            CC_CHECK_EQ(st_load.total_symbiotic_cleanings, st0.total_symbiotic_cleanings);
            CC_CHECK_EQ(st_load.total_cultural_imitations, st0.total_cultural_imitations);
            const uint32_t im_load = loaded->entities().resolve_dense(hm);
            CC_CHECK_NEAR(loaded->entities().courtship_display_score[im_load], sim.entities().courtship_display_score[im1], 1e-6f);
            CC_CHECK_NEAR(loaded->entities().courtship_song_score[im_load], sim.entities().courtship_song_score[im1], 1e-6f);

            sim.step_n(25);
            loaded->step_n(25);
            CC_CHECK_EQ(loaded->compute_state_hash(), sim.compute_state_hash());
        }

        // 3. Adversarial .ccworld bounds validation: out-of-range / NaN courtship scores & mate_selectivity rejected.
        {
            auto find_f32_offset = [](const std::vector<uint8_t>& buf, float needle) -> size_t {
                uint32_t bits = 0U;
                std::memcpy(&bits, &needle, sizeof(bits));
                uint8_t pat[4] = {
                    static_cast<uint8_t>(bits & 0xFFU),
                    static_cast<uint8_t>((bits >> 8) & 0xFFU),
                    static_cast<uint8_t>((bits >> 16) & 0xFFU),
                    static_cast<uint8_t>((bits >> 24) & 0xFFU),
                };
                for (size_t off = 32U; off + 4U <= buf.size(); ++off) {
                    if (std::memcmp(buf.data() + off, pat, 4U) == 0) {
                        return off;
                    }
                }
                return buf.size();
            };

            // Create a minimal 1-entity world with unique sentinel floats to locate exact byte offsets.
            cc::Simulation s_adv(cfg);
            cc::EntitySpawnDesc da = d1;
            da.traits.mate_selectivity = 0.61731f;
            const auto ha = s_adv.spawn_entity(da);
            const uint32_t ia = s_adv.entities().resolve_dense(ha);
            s_adv.entities_mut().courtship_display_score[ia] = 0.43197f;
            s_adv.entities_mut().courtship_song_score[ia] = 0.78241f;
            const auto adv_bytes = cc::serialize_world(s_adv);
            const size_t off_sel = find_f32_offset(adv_bytes, 0.61731f);
            const size_t off_disp = find_f32_offset(adv_bytes, 0.43197f);
            const size_t off_song = find_f32_offset(adv_bytes, 0.78241f);
            CC_CHECK(off_sel < adv_bytes.size());
            CC_CHECK(off_disp < adv_bytes.size());
            CC_CHECK(off_song < adv_bytes.size());

            auto check_adv_rejected = [&](size_t off, float bad_val) {
                if (off + 4U > adv_bytes.size()) {
                    return;
                }
                std::vector<uint8_t> bad = adv_bytes;
                uint32_t bits = 0U;
                std::memcpy(&bits, &bad_val, sizeof(bits));
                bad[off + 0U] = static_cast<uint8_t>(bits & 0xFFU);
                bad[off + 1U] = static_cast<uint8_t>((bits >> 8) & 0xFFU);
                bad[off + 2U] = static_cast<uint8_t>((bits >> 16) & 0xFFU);
                bad[off + 3U] = static_cast<uint8_t>((bits >> 24) & 0xFFU);
                patch_header_checksum(bad);
                std::string bad_err;
                CC_CHECK(cc::deserialize_world(bad.data(), bad.size(), &bad_err) == nullptr);
            };
            check_adv_rejected(off_sel, 1.5f);
            check_adv_rejected(off_sel, -0.1f);
            check_adv_rejected(off_disp, 1.25f);
            check_adv_rejected(off_disp, -0.05f);
            check_adv_rejected(off_disp, std::numeric_limits<float>::quiet_NaN());
            check_adv_rejected(off_song, 1.5f);
            check_adv_rejected(off_song, -0.25f);
        }
    }
}

void test_biome_target_and_weather_fronts_persistence() {
    for (cc::BiomeTarget target : {cc::BiomeTarget::Volcanic, cc::BiomeTarget::Swamp, cc::BiomeTarget::Tundra}) {
        cc::WorldConfig cfg{};
        cfg.world_width = 1024.0f;
        cfg.world_height = 1024.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.map_preset = cc::MapPreset::Continent;
        cfg.biome_target = target;
        cfg.enable_weather = true;
        cfg.weather_mode = (target == cc::BiomeTarget::Volcanic)
            ? cc::WeatherMode::PinnedThunderstorm
            : cc::WeatherMode::Dynamic;
        cfg.weather_intensity = 1.4f;
        cfg.initial_entities = 24;
        cfg.max_entities = 128;
        cfg.initial_micro_fauna = 24;
        cfg.max_micro_fauna = 128;
        cfg.erosion_droplets = 256;
        cfg.determinism_mode = cc::DeterminismMode::StrictBitwise;
        cfg.num_threads = 2;
        cfg.seed = 2026ULL + static_cast<uint64_t>(target);

        cc::Simulation orig(cfg);
        // Step enough ticks for dynamic weather fronts to spawn and move, or storm lightning to roll.
        orig.step_n(220);

        const auto bytes = cc::serialize_world(orig);
        std::string err;
        auto loaded = cc::deserialize_world(bytes.data(), bytes.size(), &err);
        CC_CHECK(loaded != nullptr);
        if (!loaded) {
            continue;
        }
        CC_CHECK(loaded->config().biome_target == target);
        CC_CHECK(loaded->config().weather_mode == cfg.weather_mode);
        CC_CHECK_NEAR(loaded->config().weather_intensity, cfg.weather_intensity, 1e-6f);
        CC_CHECK_EQ(loaded->compute_state_hash(), orig.compute_state_hash());

        orig.step_n(40);
        loaded->step_n(40);
        CC_CHECK_EQ(loaded->compute_state_hash(), orig.compute_state_hash());
    }
}

void test_persistence_io_errors_and_pool_corruptions() {
    // 1. Unwritable directory / null err file I/O failure paths.
    {
        cc::GenomeFileData gd{};
        gd.name = "io_fail";
        gd.genome = cc::make_archetype_genome(0U);
        const std::string bad_dir_g = "/nonexistent_dir_cc_998877/sub/test.ccgenome";
        const std::string bad_dir_w = "/nonexistent_dir_cc_998877/sub/test.ccworld";

        std::string err;
        CC_CHECK(!cc::save_genome_file(bad_dir_g, gd, &err));
        CC_CHECK(!err.empty());
        CC_CHECK(!cc::save_genome_file(bad_dir_g, gd, nullptr));

        CC_CHECK(!cc::load_genome_file(bad_dir_g, gd, nullptr));

        cc::WorldConfig cfg{};
        cfg.world_width = 256.0f;
        cfg.world_height = 256.0f;
        cfg.grid_width = 8;
        cfg.grid_height = 8;
        cfg.max_entities = 8;
        cfg.initial_entities = 0;
        cfg.enable_micro_fauna = false;
        cfg.enable_world_objects = true;
        cfg.max_world_objects = 8;
        cfg.rock_threshold = 2.0f;
        cfg.sea_level = 0.0f;
        cfg.num_threads = 1;
        cc::Simulation sim(cfg);

        err.clear();
        CC_CHECK(!cc::save_world_file(bad_dir_w, sim, &err));
        CC_CHECK(!err.empty());
        CC_CHECK(!cc::save_world_file(bad_dir_w, sim, nullptr));

        CC_CHECK(cc::load_world_file(bad_dir_w, nullptr) == nullptr);

        // Passing an existing directory path as file path must also fail cleanly.
        const std::string tmp_dir = std::filesystem::temp_directory_path().string();
        CC_CHECK(!cc::save_genome_file(tmp_dir, gd, nullptr));
        CC_CHECK(!cc::save_world_file(tmp_dir, sim, nullptr));

        // Null err on corrupt in-memory buffers must not crash.
        const uint8_t garbage[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        CC_CHECK(!cc::deserialize_genome(garbage, sizeof(garbage), gd, nullptr));
        CC_CHECK(cc::deserialize_world(garbage, sizeof(garbage), nullptr) == nullptr);
    }

    // 2. Valid-checksum corrupt AcousticField, WorldEffectPool, and WorldObjectPool rejections.
    {
        cc::WorldConfig cfg{};
        cfg.world_width = 256.0f;
        cfg.world_height = 256.0f;
        cfg.grid_width = 8;
        cfg.grid_height = 8;
        cfg.max_entities = 8;
        cfg.initial_entities = 0;
        cfg.enable_micro_fauna = false;
        cfg.enable_world_objects = true;
        cfg.max_world_objects = 8;
        cfg.rock_threshold = 2.0f;
        cfg.sea_level = 0.0f;
        cfg.num_threads = 1;
        cc::Simulation sim(cfg);

        // 1 AcousticEvent with sentinel source_id.
        cc::AcousticEvent ev{};
        ev.x = 128.0f;
        ev.y = 128.0f;
        ev.z = 5.0f;
        ev.intensity = 0.85f;
        ev.radius = 64.0f;
        ev.pitch = 0.5f;
        ev.source_id = 0x1122334455667788ULL;
        ev.kind = cc::SoundKind::Alarm;
        ev.is_underwater = 0U;
        CC_CHECK(sim.acoustics_mut().emit(ev));

        // 1 WorldEffect with sentinel source_id.
        cc::WorldEffectDesc we{};
        we.kind = cc::WorldEffectKind::InkCloud;
        we.source_id = 0x8877665544332211ULL;
        we.x = 100.0f;
        we.y = 100.0f;
        we.z = 5.0f;
        we.radius = 4.0f;
        we.max_radius = 8.0f;
        we.max_age_ticks = 60U;
        CC_CHECK(sim.world_effects_mut().spawn(we));

        // 1 WorldObject (Carcass) with sentinel species_id.
        cc::WorldObjectDesc wo{};
        wo.kind = cc::ObjectKind::Carcass;
        wo.x = 90.0f;
        wo.y = 90.0f;
        wo.z = 5.0f;
        wo.radius = 2.0f;
        wo.biomass = 0.5f;
        wo.species_id = 0x55AA1234U;
        wo.max_age_ticks = 300U;
        CC_CHECK(sim.world_objects_mut().spawn(wo, nullptr).is_valid());

        const auto base = cc::serialize_world(sim);
        std::string err;
        CC_CHECK(cc::deserialize_world(base.data(), base.size(), &err) != nullptr);

        auto find_u64 = [&](uint64_t val) -> size_t {
            for (size_t off = 32U; off + 8U <= base.size(); ++off) {
                uint64_t got = 0ULL;
                std::memcpy(&got, base.data() + off, 8U);
                if (got == val) {
                    return off;
                }
            }
            return base.size();
        };

        // 2a. Corrupt AcousticField sub-section.
        const size_t ac_src_off = find_u64(0x1122334455667788ULL);
        CC_CHECK(ac_src_off >= 60U && ac_src_off < base.size());
        if (ac_src_off >= 60U && ac_src_off < base.size()) {
            const size_t ac_cnt_off = ac_src_off - 28U;
            const size_t ac_inten_off = ac_src_off - 12U;
            const size_t ac_kind_off = ac_src_off + 20U;
            const size_t ac_uw_off = ac_src_off + 21U;

            auto check_ac = [&](auto mutator) {
                auto bad = base;
                mutator(bad);
                patch_header_checksum(bad);
                CC_CHECK(cc::deserialize_world(bad.data(), bad.size(), &err) == nullptr);
            };
            check_ac([&](auto& b) {
                const uint32_t over_cap = cc::kMaxAcousticEvents + 1U;
                std::memcpy(b.data() + ac_cnt_off, &over_cap, 4U);
            });
            check_ac([&](auto& b) {
                const float neg_i = -0.25f;
                std::memcpy(b.data() + ac_inten_off, &neg_i, 4U);
            });
            check_ac([&](auto& b) {
                b[ac_kind_off] = static_cast<uint8_t>(cc::SoundKind::Count);
            });
            check_ac([&](auto& b) {
                b[ac_uw_off] = 2U;
            });
        }

        // 2b. Corrupt WorldEffectPool sub-section.
        const size_t we_src_off = find_u64(0x8877665544332211ULL);
        CC_CHECK(we_src_off >= 37U && we_src_off < base.size());
        if (we_src_off >= 37U && we_src_off < base.size()) {
            const size_t we_cnt_off = we_src_off - 5U;
            const size_t we_kind_off = we_src_off - 1U;
            const size_t we_rad_off = we_src_off + 44U;
            const size_t we_colr_off = we_src_off + 52U;
            const size_t we_maxage_off = we_src_off + 70U;

            auto check_we = [&](auto mutator) {
                auto bad = base;
                mutator(bad);
                patch_header_checksum(bad);
                CC_CHECK(cc::deserialize_world(bad.data(), bad.size(), &err) == nullptr);
            };
            check_we([&](auto& b) {
                const uint32_t over_cap = cc::kMaxWorldEffects + 1U;
                std::memcpy(b.data() + we_cnt_off, &over_cap, 4U);
            });
            check_we([&](auto& b) {
                b[we_kind_off] = static_cast<uint8_t>(cc::kWorldEffectKindCount);
            });
            check_we([&](auto& b) {
                const float zero_r = 0.0f;
                std::memcpy(b.data() + we_rad_off, &zero_r, 4U);
            });
            check_we([&](auto& b) {
                const float bad_c = 1.5f;
                std::memcpy(b.data() + we_colr_off, &bad_c, 4U);
            });
            check_we([&](auto& b) {
                const uint16_t zero_age = 0U;
                std::memcpy(b.data() + we_maxage_off, &zero_age, 2U);
            });
        }

        // 2c. Corrupt WorldObjectPool header & entry fields.
        // Header pattern: wo_cap=8 (u32), wo_cnt=1 (u32), wo_next_id=2 (u64), wo_free_top=7 (u32).
        const uint8_t wo_hdr_pat[20] = {
            8, 0, 0, 0,
            1, 0, 0, 0,
            2, 0, 0, 0, 0, 0, 0, 0,
            7, 0, 0, 0
        };
        size_t wo_hdr_off = base.size();
        for (size_t off = 32U; off + 20U <= base.size(); ++off) {
            if (std::memcmp(base.data() + off, wo_hdr_pat, 20U) == 0) {
                wo_hdr_off = off;
                break;
            }
        }
        CC_CHECK(wo_hdr_off < base.size());
        if (wo_hdr_off < base.size()) {
            auto check_wo = [&](auto mutator) {
                auto bad = base;
                mutator(bad);
                patch_header_checksum(bad);
                CC_CHECK(cc::deserialize_world(bad.data(), bad.size(), &err) == nullptr);
            };
            // wo_cnt > wo_cap (count = 9 > cap = 8)
            check_wo([&](auto& b) {
                const uint32_t bad_cnt = 9U;
                std::memcpy(b.data() + wo_hdr_off + 4U, &bad_cnt, 4U);
            });
            // wo_cap != cfg.max_world_objects
            check_wo([&](auto& b) {
                const uint32_t bad_cap = 16U;
                std::memcpy(b.data() + wo_hdr_off, &bad_cap, 4U);
            });
            // wo_cnt + wo_free_top != wo_cap
            check_wo([&](auto& b) {
                const uint32_t bad_ft = 6U;
                std::memcpy(b.data() + wo_hdr_off + 16U, &bad_ft, 4U);
            });
        }
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_genome_roundtrip_memory_and_file);
    CC_RUN_TEST(test_world_roundtrip_and_bitwise_continuation);
    CC_RUN_TEST(test_world_persistence_preserves_handles_latches_and_empty_world);
    CC_RUN_TEST(test_corrupt_and_adversarial_inputs_rejected);
    CC_RUN_TEST(test_persistence_v2_3d_fields_config_and_sculpt_continuation);
    CC_RUN_TEST(test_mutate_active_entity_near_neighbor_save_load_determinism);
    CC_RUN_TEST(test_mutate_host_with_latched_parasite_and_custom_single_segment_hp_persistence);
    CC_RUN_TEST(test_deserialize_world_thread_override_determinism);
    CC_RUN_TEST(test_milestone_b_world_effects_and_patterns_persistence);
    CC_RUN_TEST(test_milestone_c_world_objects_carrying_and_tides_persistence);
    CC_RUN_TEST(test_terrain_sculpt_over_carrying_entity_and_world_objects_persistence);
    CC_RUN_TEST(test_terrain_sculpt_toroidal_seam_adjacent_and_overflying_carrier_persistence);
    CC_RUN_TEST(test_milestone_d_courtship_traits_scores_and_counters_persistence);
    CC_RUN_TEST(test_biome_target_and_weather_fronts_persistence);
    CC_RUN_TEST(test_persistence_io_errors_and_pool_corruptions);
    return cc_test::summary("test_persistence");
}
