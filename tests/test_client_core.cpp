#include "test_framework.hpp"

#include "cc/morphology.hpp"
#include "cc/protocol.hpp"
#include "cc/simulation.hpp"
#include "cc/wasm_client_core.hpp"
#include "cc/wire_format.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

void write_u16_le(std::vector<uint8_t>& buf, size_t off, uint16_t v) {
    buf[off] = static_cast<uint8_t>(v & 0xFFU);
    buf[off + 1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
}

void write_u32_le(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
    buf[off] = static_cast<uint8_t>(v & 0xFFU);
    buf[off + 1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    buf[off + 2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
    buf[off + 3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

uint32_t read_u32_f(const float* p) {
    uint32_t v = 0U;
    std::memcpy(&v, p, 4);
    return v;
}

int32_t ingest_vec(const std::vector<uint8_t>& pkt, double now_ms = 100.0) {
    uint8_t* ptr = cc_wasm_packet_buf_ptr(static_cast<uint32_t>(pkt.size()));
    if (!ptr) return kWasmIngestInvalid;
    if (!pkt.empty()) {
        std::memcpy(ptr, pkt.data(), pkt.size());
    }
    return cc_wasm_ingest_packet(static_cast<uint32_t>(pkt.size()), now_ms);
}

std::array<float, 16> mat4_mul(const std::array<float, 16>& a, const std::array<float, 16>& b) {
    std::array<float, 16> out{};
    for (int col = 0; col < 4; ++col) {
        const float b0 = b[col * 4];
        const float b1 = b[col * 4 + 1];
        const float b2 = b[col * 4 + 2];
        const float b3 = b[col * 4 + 3];
        out[col * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
        out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
        out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
        out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
}

std::array<float, 16> mat4_ortho(
    float left,
    float right,
    float bottom,
    float top,
    float near_z,
    float far_z
) {
    std::array<float, 16> out{};
    const float lr = 1.0f / (left - right);
    const float bt = 1.0f / (bottom - top);
    const float nf = 1.0f / (near_z - far_z);
    out[0] = -2.0f * lr;
    out[5] = -2.0f * bt;
    out[10] = 2.0f * nf;
    out[12] = (left + right) * lr;
    out[13] = (top + bottom) * bt;
    out[14] = (far_z + near_z) * nf;
    out[15] = 1.0f;
    return out;
}

std::array<float, 16> mat4_look_at(
    const std::array<float, 3>& eye,
    const std::array<float, 3>& target,
    const std::array<float, 3>& up
) {
    float zx = eye[0] - target[0];
    float zy = eye[1] - target[1];
    float zz = eye[2] - target[2];
    float len = std::sqrt(zx * zx + zy * zy + zz * zz);
    if (len < 1e-6f) {
        zx = 0.0f;
        zy = 0.0f;
        zz = 1.0f;
    } else {
        zx /= len;
        zy /= len;
        zz /= len;
    }

    float xx = up[1] * zz - up[2] * zy;
    float xy = up[2] * zx - up[0] * zz;
    float xz = up[0] * zy - up[1] * zx;
    len = std::sqrt(xx * xx + xy * xy + xz * xz);
    if (len < 1e-6f) {
        xx = 1.0f;
        xy = 0.0f;
        xz = 0.0f;
    } else {
        xx /= len;
        xy /= len;
        xz /= len;
    }

    const float yx = zy * xz - zz * xy;
    const float yy = zz * xx - zx * xz;
    const float yz = zx * xy - zy * xx;

    std::array<float, 16> out{};
    out[0] = xx;  out[1] = yx;  out[2] = zx;  out[3] = 0.0f;
    out[4] = xy;  out[5] = yy;  out[6] = zy;  out[7] = 0.0f;
    out[8] = xz;  out[9] = yz;  out[10] = zz; out[11] = 0.0f;
    out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    out[15] = 1.0f;
    return out;
}

std::array<float, 16> build_topdown_ortho_vp(
    float cx,
    float cy,
    float half_w,
    float half_h,
    float eye_z = 1200.0f
) {
    const auto proj = mat4_ortho(-half_w, half_w, -half_h, half_h, 1.0f, 3000.0f);
    const auto view = mat4_look_at({cx, cy, eye_z}, {cx, cy, 0.0f}, {0.0f, 1.0f, 0.0f});
    return mat4_mul(proj, view);
}

void test_protocol_v4_round_trip_decode() {
    CC_CHECK_EQ(cc_wasm_init(131072U), 1);

    cc::WorldConfig cfg{};
    cfg.world_width = 1024.0f;
    cfg.world_height = 1024.0f;
    cfg.grid_width = 128;
    cfg.grid_height = 128;
    cfg.initial_entities = 24;
    cfg.max_entities = 256;
    cfg.initial_micro_fauna = 40;
    cfg.enable_ecology = true;
    cfg.enable_social = true;
    cfg.enable_world_objects = true;
    cfg.erosion_droplets = 0;
    cfg.num_threads = 2;
    cfg.seed = 4242;
    cfg.map_preset = cc::MapPreset::RiverDelta;
    cfg.biome_target = cc::BiomeTarget::Swamp;
    cfg.weather_mode = cc::WeatherMode::PinnedRain;
    cfg.weather_intensity = 1.25f;
    cfg.start_origin = cc::StartOrigin::MultiHabitat;
    cfg.sea_level = 0.40f;
    cfg.terrain_height_scale = 160.0f;

    cc::Simulation sim(cfg);
    // Add world objects & effects so Sections D..H are exercised end-to-end
    cc::WorldObjectDesc obj{};
    obj.kind = cc::ObjectKind::Egg;
    obj.x = 220.0f;
    obj.y = 220.0f;
    obj.z = sim.fields().sample_height(220.0f, 220.0f) + 2.0f;
    obj.radius = 2.2f;
    obj.biomass = 0.35f;
    const cc::Genome eg = cc::make_archetype_genome(0U);
    CC_CHECK(sim.world_objects_mut().spawn(obj, &eg).is_valid());

    cc::WorldEffectDesc ef{};
    ef.kind = cc::WorldEffectKind::AcousticRing;
    ef.x = 240.0f;
    ef.y = 240.0f;
    ef.z = 40.0f;
    ef.radius = 16.0f;
    ef.max_age_ticks = 30;
    ef.color_r = 0.2f;
    ef.color_g = 0.8f;
    ef.color_b = 1.0f;
    CC_CHECK(sim.world_effects_mut().spawn(ef));

    const auto init_pkt = cc::encode_world_init(sim, 7U);
    CC_CHECK_EQ(ingest_vec(init_pkt, 10.0), kWasmIngestWorldInit);

    const WasmFrameDescriptor* desc = cc_wasm_get_frame_desc();
    CC_CHECK(desc != nullptr);
    CC_CHECK_EQ(desc->world_epoch, 7U);
    CC_CHECK_NEAR(desc->world_width, 1024.0f, 1e-4f);
    CC_CHECK_NEAR(desc->world_height, 1024.0f, 1e-4f);
    CC_CHECK_NEAR(desc->terrain_height_scale, 160.0f, 1e-4f);
    CC_CHECK_EQ(desc->grid_width, 128U);
    CC_CHECK_EQ(desc->grid_height, 128U);
    CC_CHECK_EQ(desc->terrain_chunk_cols, 2U);
    CC_CHECK_EQ(desc->terrain_chunk_rows, 2U);
    CC_CHECK_EQ(desc->map_preset, static_cast<uint32_t>(cc::MapPreset::RiverDelta));
    CC_CHECK_EQ(desc->biome_target, static_cast<uint32_t>(cc::BiomeTarget::Swamp));
    CC_CHECK_EQ(desc->start_origin, static_cast<uint32_t>(cc::StartOrigin::MultiHabitat));
    CC_CHECK_NEAR(desc->weather_intensity, 1.25f, 1e-4f);
    CC_CHECK_EQ(desc->tex_dirty_mask, kWasmTexDirtyEco | kWasmTexDirtyPhero | kWasmTexDirtyHeight);

    uint32_t tex_w = 0U, tex_h = 0U;
    CC_CHECK(cc_wasm_get_height_rgba_ptr(&tex_w, &tex_h) != nullptr);
    CC_CHECK_EQ(tex_w, 128U);
    CC_CHECK_EQ(tex_h, 128U);
    CC_CHECK(cc_wasm_get_eco_rgba_ptr(&tex_w, &tex_h) != nullptr);
    CC_CHECK_EQ(tex_w, 128U);
    CC_CHECK(cc_wasm_get_phero_rgba_ptr(&tex_w, &tex_h) != nullptr);
    CC_CHECK_EQ(tex_w, 128U);
    cc_wasm_clear_tex_dirty(kWasmTexDirtyEco | kWasmTexDirtyPhero | kWasmTexDirtyHeight);
    CC_CHECK_EQ(desc->tex_dirty_mask, 0U);

    // Step once and construct snapshot with both Near-AOI & Macro entities, plus a Latch & SocialLink
    sim.step();
    auto snap0 = cc::capture_frame_snapshot(sim, 7U, false, false, 15, 60.0f, false);
    CC_CHECK(snap0.entities.size() >= 10U);
    const uint64_t near_id = snap0.entities[0].id;
    const float near_x = snap0.entities[0].x;
    const float near_y = snap0.entities[0].y;
    const uint32_t near_slot = snap0.entities[0].slot;

    // Pick a second entity far away (or force its coords) to guarantee Macro tier population
    snap0.entities[1].x = 950.0f;
    snap0.entities[1].y = 950.0f;
    snap0.entities[0].x = 120.0f;
    snap0.entities[0].y = 120.0f;
    snap0.entities[0].group_id = 42U;
    snap0.entities[0].group_size = 3U;
    snap0.latches.push_back(cc::SnapshotLatch{near_id, 120.0f, 120.0f, 30.0f, 130.0f, 125.0f, 32.0f, 2U});
    snap0.social_links.push_back(cc::SnapshotSocialLink{near_id, 120.0f, 120.0f, 30.0f, 150.0f, 140.0f, 30.0f, 1U});

    cc::ClientViewState view{};
    view.has_view = true;
    view.cam_x = 120.0f;
    view.cam_y = 120.0f;
    view.aoi_radius = 200.0f;
    view.px_per_unit = 0.5f;

    cc::DeltaEncoderState enc;
    const auto kf_pkt = enc.encode_delta(snap0, true, view);
    CC_CHECK_EQ(ingest_vec(kf_pkt, 50.0), kWasmIngestFrameDelta);

    CC_CHECK_EQ(desc->tick, snap0.tick);
    CC_CHECK_EQ(desc->world_epoch, 7U);
    CC_CHECK_EQ(desc->alive_count, static_cast<uint32_t>(snap0.entities.size()));
    CC_CHECK_EQ(desc->speed_x10, 15U);
    CC_CHECK_EQ(desc->weather_kind, static_cast<uint32_t>(cc::WeatherKind::Rain));
    CC_CHECK(desc->precip_intensity > 0.35f);
    CC_CHECK(desc->cloud_cover > 0.50f);

    // Verify Near-AOI entity pose lookup
    float pose7[7] = {};
    CC_CHECK_EQ(cc_wasm_get_entity_pose(
        static_cast<uint32_t>(near_id & 0xFFFFFFFFULL),
        static_cast<uint32_t>(near_id >> 32U),
        50.0, pose7
    ), 1);
    CC_CHECK_NEAR(pose7[0], 120.0f, 1e-3f);
    CC_CHECK_NEAR(pose7[1], 120.0f, 1e-3f);

    // Build frame with frustum covering the entire 1024x1024 world
    const auto vp = build_topdown_ortho_vp(512.0f, 512.0f, 600.0f, 600.0f, 1000.0f);
    const float eye[3] = {120.0f, 120.0f, 300.0f};
    cc_wasm_set_brush_state(1, 200.0f, 200.0f, 32.0f, 0xFF00FF00U);
    cc_wasm_set_vision_state(1, 90.0f, 0.7f, 0.5f, 0.1f, 0.0f);
    cc_wasm_build_frame(
        50.0, vp.data(), eye, 0.5f, kWasmQualityPixel2x,
        kWasmOverlaySocial | kWasmOverlayVision,
        static_cast<uint32_t>(near_id & 0xFFFFFFFFULL),
        static_cast<uint32_t>(near_id >> 32U)
    );
    CC_CHECK(desc->organ_total_count >= 1U);
    CC_CHECK(desc->macro_count >= 1U);
    CC_CHECK(desc->micro_count >= 1U);
    CC_CHECK_EQ(desc->world_obj_counts[1], 1U); // Egg is bucket 1
    CC_CHECK_EQ(desc->effect_counts[1], 0U);    // AcousticRing hidden unless kWasmOverlayAcoustics is set
    CC_CHECK(desc->line_vert_count >= 120U);    // latches, social links, halo, vision cone, brush + 3D rain streaks

    cc_wasm_build_frame(
        50.0, vp.data(), eye, 0.5f, kWasmQualityPixel2x,
        kWasmOverlaySocial | kWasmOverlayVision | kWasmOverlayAcoustics,
        static_cast<uint32_t>(near_id & 0xFFFFFFFFULL),
        static_cast<uint32_t>(near_id >> 32U)
    );
    CC_CHECK(desc->effect_counts[1] >= 1U);     // AcousticRing emitted when kWasmOverlayAcoustics is enabled

    // Incremental delta: move entity 0, remove entity 2, and reuse near_slot with a new ID
    auto snap1 = snap0;
    snap1.tick += 1ULL;
    // Reuse near_slot for a brand new entity ID inside AOI -> triggers Section A removal + Section B re-creation
    snap1.entities[0].id = near_id + 100000ULL;
    snap1.entities[0].slot = near_slot;
    snap1.entities[0].x = 124.0f;
    snap1.entities[0].y = 122.0f;
    (void)near_x;
    (void)near_y;
    // Remove an entity from Near-AOI by moving it out of AOI (or erasing if in AOI)
    if (snap1.entities.size() > 3U) {
        snap1.entities.erase(snap1.entities.begin() + 2);
    }

    const auto delta_pkt = enc.encode_delta(snap1, false, view);
    CC_CHECK((delta_pkt[2] & cc::kFrameFlagKeyframe) == 0U);
    CC_CHECK_EQ(ingest_vec(delta_pkt, 83.3), kWasmIngestFrameDelta);

    // Old occupant of near_slot must be gone; new occupant must be present
    CC_CHECK_EQ(cc_wasm_get_entity_pose(
        static_cast<uint32_t>(near_id & 0xFFFFFFFFULL),
        static_cast<uint32_t>(near_id >> 32U),
        83.3, pose7
    ), 0);
    const uint64_t new_id = near_id + 100000ULL;
    CC_CHECK_EQ(cc_wasm_get_entity_pose(
        static_cast<uint32_t>(new_id & 0xFFFFFFFFULL),
        static_cast<uint32_t>(new_id >> 32U),
        83.3, pose7
    ), 1);

    // MSG_FIELD_SNAPSHOT round-trip
    const uint8_t fmask = static_cast<uint8_t>(cc::kFieldLayerPlant | cc::kFieldLayerPhero0 | cc::kFieldLayerTerrain);
    const auto field_pkt = cc::encode_field_snapshot(sim, fmask);
    CC_CHECK_EQ(ingest_vec(field_pkt, 100.0), kWasmIngestFieldSnapshot);
    CC_CHECK((desc->tex_dirty_mask & (kWasmTexDirtyEco | kWasmTexDirtyPhero | kWasmTexDirtyHeight)) ==
             (kWasmTexDirtyEco | kWasmTexDirtyPhero | kWasmTexDirtyHeight));
    cc_wasm_clear_tex_dirty(kWasmTexDirtyEco | kWasmTexDirtyPhero | kWasmTexDirtyHeight);

    // MSG_TERRAIN_PATCH round-trip
    CC_CHECK(sim.apply_terrain_sculpt_brush(128.0f, 128.0f, 24.0f, 15.0f) > 0U);
    cc::TerrainDirtyRect drect{};
    CC_CHECK(sim.fields_mut().consume_dirty_rect(drect));
    const auto patch_pkt = cc::encode_terrain_patch(sim, drect);
    CC_CHECK_EQ(ingest_vec(patch_pkt, 120.0), kWasmIngestTerrainPatch);
    CC_CHECK((desc->tex_dirty_mask & kWasmTexDirtyHeight) != 0U);
}

void test_malformed_and_truncated_packets() {
    CC_CHECK_EQ(cc_wasm_init(131072U), 1);
    CC_CHECK_EQ(cc_wasm_get_last_error(), 0);

    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 4;
    cfg.max_entities = 64;
    cfg.initial_micro_fauna = 0;
    cfg.erosion_droplets = 0;
    cfg.num_threads = 1;
    cc::Simulation sim(cfg);

    CC_CHECK_EQ(ingest_vec(cc::encode_world_init(sim, 3U), 10.0), kWasmIngestWorldInit);
    auto snap = cc::capture_frame_snapshot(sim, 3U, false, false, 10, 60.0f, false);
    cc::DeltaEncoderState enc;
    const auto good_delta = enc.encode_delta(snap, true);
    CC_CHECK_EQ(ingest_vec(good_delta, 20.0), kWasmIngestFrameDelta);

    const uint64_t valid_id = snap.entities[0].id;
    const WasmFrameDescriptor* desc = cc_wasm_get_frame_desc();
    CC_CHECK_EQ(desc->world_epoch, 3U);

    // 1. Oversized / undersized / invalid versions / unknown msg types
    CC_CHECK_EQ(cc_wasm_ingest_packet(0U, 30.0), kWasmIngestInvalid);
    CC_CHECK_EQ(cc_wasm_ingest_packet(3U, 30.0), kWasmIngestInvalid);
    CC_CHECK_EQ(cc_wasm_ingest_packet(0xFFFFFFFFU, 30.0), kWasmIngestInvalid);

    for (uint8_t bad_ver : {uint8_t{0U}, uint8_t{3U}, uint8_t{5U}}) {
        auto bad = good_delta;
        bad[1] = bad_ver;
        CC_CHECK_EQ(ingest_vec(bad, 30.0), kWasmIngestInvalid);
    }
    {
        auto bad_type = good_delta;
        bad_type[0] = 0x7FU;
        CC_CHECK_EQ(ingest_vec(bad_type, 30.0), kWasmIngestInvalid);
    }

    // 2. Corrupt / truncated MSG_WORLD_INIT
    {
        const auto wi = cc::encode_world_init(sim, 9U);
        // Truncated header
        std::vector<uint8_t> trunc_hdr(wi.begin(), wi.begin() + 50);
        CC_CHECK_EQ(ingest_vec(trunc_hdr, 30.0), kWasmIngestInvalid);
        // Truncated grid payload
        std::vector<uint8_t> trunc_grid(wi.begin(), wi.end() - 10);
        CC_CHECK_EQ(ingest_vec(trunc_grid, 30.0), kWasmIngestInvalid);
        // Zero / excessive grid dims
        auto bad_gw = wi;
        write_u32_le(bad_gw, 24, 0U);
        CC_CHECK_EQ(ingest_vec(bad_gw, 30.0), kWasmIngestInvalid);
        write_u32_le(bad_gw, 24, 4096U);
        CC_CHECK_EQ(ingest_vec(bad_gw, 30.0), kWasmIngestInvalid);
        // NaN / Inf world_width or terrain_height_scale
        auto bad_f = wi;
        write_u32_le(bad_f, 16, 0x7FC00000U); // quiet NaN
        CC_CHECK_EQ(ingest_vec(bad_f, 30.0), kWasmIngestInvalid);
        bad_f = wi;
        write_u32_le(bad_f, 36, 0x7F800000U); // +Inf
        CC_CHECK_EQ(ingest_vec(bad_f, 30.0), kWasmIngestInvalid);
    }

    // 3. Truncated & overflowing-count MSG_FRAME_DELTA
    {
        std::vector<uint8_t> trunc_hdr(good_delta.begin(), good_delta.begin() + 47);
        CC_CHECK_EQ(ingest_vec(trunc_hdr, 30.0), kWasmIngestInvalid);

        // Minimal 48B header + overflowing counts in every section
        std::vector<uint8_t> min_delta(cc::kWireFrameDeltaHdrBytes + 9U * 4U, 0U);
        min_delta[0] = static_cast<uint8_t>(cc::WireMsgType::FrameDelta);
        min_delta[1] = cc::kWireProtocolVersion;
        min_delta[2] = cc::kFrameFlagHasMacro;
        // Sanity check: all zero counts => valid empty delta
        CC_CHECK_EQ(ingest_vec(min_delta, 30.0), kWasmIngestFrameDelta);

        // Overflow each count one by one
        for (size_t sec = 0; sec < 9; ++sec) {
            auto bad = min_delta;
            write_u32_le(bad, cc::kWireFrameDeltaHdrBytes + sec * 4U, 0x7FFFFFFFU);
            CC_CHECK_EQ(ingest_vec(bad, 30.0), kWasmIngestInvalid);
        }

        // Section B with grown_count > kWireMaxBodySegments (25 > 24)
        std::vector<uint8_t> bad_seg(
            cc::kWireFrameDeltaHdrBytes + 4U + 4U + cc::kWireStructEntHdrBytes + 25U * cc::kWireSegBytes + 7U * 4U,
            0U
        );
        bad_seg[0] = static_cast<uint8_t>(cc::WireMsgType::FrameDelta);
        bad_seg[1] = cc::kWireProtocolVersion;
        write_u32_le(bad_seg, cc::kWireFrameDeltaHdrBytes + 4U, 1U); // struct_cnt = 1
        bad_seg[cc::kWireFrameDeltaHdrBytes + 8U + 28U] = 25U;        // grown_count = 25 (> 24)
        CC_CHECK_EQ(ingest_vec(bad_seg, 30.0), kWasmIngestInvalid);

        // Truncated right in the middle of good_delta
        std::vector<uint8_t> half_delta(good_delta.begin(), good_delta.begin() + static_cast<std::ptrdiff_t>(good_delta.size() / 2));
        CC_CHECK_EQ(ingest_vec(half_delta, 30.0), kWasmIngestInvalid);
    }

    // 4. Invalid slot IDs (>= slot_cap) and NaN/Inf floats inside a structurally valid FRAME_DELTA
    {
        auto pkt = good_delta;
        // First struct entry slot is at offset kWireFrameDeltaHdrBytes (76) + 4 (rem_cnt=0) + 4 (struct_cnt) = 84
        write_u32_le(pkt, cc::kWireFrameDeltaHdrBytes + 8U, 999999U); // >= slot_cap (131072)
        // Corrupt sea_level_z at header offset 44 with NaN
        write_u32_le(pkt, 44U, 0x7FC00000U);
        // Corrupt measured_tps at header offset 20 with Inf
        write_u32_le(pkt, 20U, 0x7F800000U);
        // Must handle gracefully without OOB read/write and reject/skip the invalid-slot entity
        CC_CHECK_EQ(ingest_vec(pkt, 35.0), kWasmIngestFrameDelta);

        float skipped_pose7[7] = {};
        CC_CHECK_EQ(cc_wasm_get_entity_pose(
            static_cast<uint32_t>(valid_id & 0xFFFFFFFFULL),
            static_cast<uint32_t>(valid_id >> 32U),
            35.0, skipped_pose7
        ), 0);

        const auto vp = build_topdown_ortho_vp(256.0f, 256.0f, 400.0f, 400.0f);
        const float eye[3] = {256.0f, 256.0f, 400.0f};
        cc_wasm_build_frame(35.0, vp.data(), eye, 0.5f, kWasmQualityPixel2x, 0U, 0U, 0U);
        CC_CHECK(std::isfinite(desc->measured_tps));
        CC_CHECK(std::isfinite(desc->sea_level_z));
    }

    // 5. Corrupt FIELD_SNAPSHOT & TERRAIN_PATCH rejected cleanly
    {
        const auto fs = cc::encode_field_snapshot(sim, cc::kFieldLayerPlant);
        std::vector<uint8_t> fs_trunc(fs.begin(), fs.end() - 5);
        CC_CHECK_EQ(ingest_vec(fs_trunc, 40.0), kWasmIngestInvalid);

        auto fs_bad_dim = fs;
        write_u32_le(fs_bad_dim, 4U, 512U); // > kMaxFieldOverlayDim (256)
        CC_CHECK_EQ(ingest_vec(fs_bad_dim, 40.0), kWasmIngestInvalid);

        // TERRAIN_PATCH with mismatched grid_width or out-of-bounds rect
        std::vector<uint8_t> tp(cc::kWireTerrainPatchHdrBytes + 7U, 0U);
        tp[0] = static_cast<uint8_t>(cc::WireMsgType::TerrainPatch);
        tp[1] = cc::kWireProtocolVersion;
        write_u32_le(tp, 4U, 32U);
        write_u32_le(tp, 8U, 32U);
        write_u16_le(tp, 12U, 31U); // x0
        write_u16_le(tp, 14U, 0U);  // y0
        write_u16_le(tp, 16U, 2U);  // rw=2 -> x0+rw = 33 > 32
        write_u16_le(tp, 18U, 1U);  // rh=1
        CC_CHECK_EQ(ingest_vec(tp, 40.0), kWasmIngestInvalid);

        write_u16_le(tp, 16U, 0U); // rw=0 invalid
        CC_CHECK_EQ(ingest_vec(tp, 40.0), kWasmIngestInvalid);
    }

    // Native builds only set last_error on __wasm32__ memory-grow failure; remains 0 on kWasmIngestInvalid
    CC_CHECK_EQ(cc_wasm_get_last_error(), 0);

    // Re-ingest valid keyframe & confirm valid entity state wasn't permanently poisoned
    CC_CHECK_EQ(ingest_vec(good_delta, 45.0), kWasmIngestFrameDelta);
    float pose7[7] = {};
    CC_CHECK_EQ(cc_wasm_get_entity_pose(
        static_cast<uint32_t>(valid_id & 0xFFFFFFFFULL),
        static_cast<uint32_t>(valid_id >> 32U),
        45.0, pose7
    ), 1);
}

void test_100k_capacity_frustum_culling_and_lod2_folding() {
    CC_CHECK_EQ(cc_wasm_init(131072U), 1);

    // Minimal valid WORLD_INIT (16384x16384 world, 64x64 grid)
    cc::WorldConfig cfg{};
    cfg.world_width = 16384.0f;
    cfg.world_height = 16384.0f;
    cfg.grid_width = 64;
    cfg.grid_height = 64;
    cfg.initial_entities = 0;
    cfg.max_entities = 64;
    cfg.initial_micro_fauna = 0;
    cfg.erosion_droplets = 0;
    cfg.num_threads = 1;
    cc::Simulation sim(cfg);
    CC_CHECK_EQ(ingest_vec(cc::encode_world_init(sim, 1U), 0.0), kWasmIngestWorldInit);

    // Build a FrameSnapshot with 3 Near-AOI creatures + 105,000 Macro creatures
    // (60,000 inside [200..1800]x[200..1800], 45,000 outside at [12000..16000]x[12000..16000])
    constexpr uint32_t kNearTestCount = 3U;
    constexpr uint32_t kInFrustumMacro = 60000U;
    constexpr uint32_t kOutFrustumMacro = 45000U;
    constexpr uint32_t kTotalMacro = kInFrustumMacro + kOutFrustumMacro;

    // 3 Near-AOI entities:
    //  [0]: Close inside frustum (500, 500, 20) -> LOD0 organs
    //  [1]: Distant inside wide frustum (500, 3200, 20) -> dist >= 2200 from cam(500,500,500), NOT selected -> folds to LOD2 macro!
    //  [2]: Distant inside wide frustum (800, 3200, 20) -> dist >= 2200 from cam(500,500,500), SELECTED -> stays Near-AOI!
    const uint64_t selected_id = 1003ULL;
    const uint32_t struct_ent_bytes = cc::kWireStructEntHdrBytes + cc::kWireSegBytes;
    const size_t pkt_size =
        cc::kWireFrameDeltaHdrBytes +
        4U +                                                // rem_cnt = 0
        4U + kNearTestCount * struct_ent_bytes +            // struct_cnt = 3
        4U + kNearTestCount * cc::kWireNearKinBytes +       // kin_cnt = 3
        4U + kTotalMacro * cc::kWireMacroBytes +            // macro_cnt = 105,000
        5U * 4U;                                            // D, E, F, G, H = 0

    uint8_t* buf = cc_wasm_packet_buf_ptr(static_cast<uint32_t>(pkt_size));
    CC_CHECK(buf != nullptr);
    std::memset(buf, 0, pkt_size);

    auto wr_u16 = [&](size_t off, uint16_t v) {
        buf[off] = static_cast<uint8_t>(v & 0xFFU);
        buf[off + 1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    };
    auto wr_u32 = [&](size_t off, uint32_t v) {
        buf[off] = static_cast<uint8_t>(v & 0xFFU);
        buf[off + 1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
        buf[off + 2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
        buf[off + 3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
    };
    auto wr_u64 = [&](size_t off, uint64_t v) {
        for (size_t i = 0; i < 8; ++i) buf[off + i] = static_cast<uint8_t>((v >> (i * 8U)) & 0xFFULL);
    };
    auto wr_f32 = [&](size_t off, float v) {
        uint32_t bits = 0U;
        std::memcpy(&bits, &v, 4);
        wr_u32(off, bits);
    };

    buf[0] = static_cast<uint8_t>(cc::WireMsgType::FrameDelta);
    buf[1] = cc::kWireProtocolVersion;
    buf[2] = cc::kFrameFlagPaused | cc::kFrameFlagKeyframe | cc::kFrameFlagHasMacro;
    buf[3] = 10U;
    wr_u32(12U, 1U); // frame_seq
    wr_u32(16U, 1U); // world_epoch
    wr_u32(40U, kNearTestCount + kTotalMacro);
    wr_f32(44U, 20.0f);

    size_t off = cc::kWireFrameDeltaHdrBytes;
    wr_u32(off, 0U); off += 4U; // rem_cnt = 0
    wr_u32(off, kNearTestCount); off += 4U; // struct_cnt = 3
    for (uint32_t i = 0; i < kNearTestCount; ++i) {
        wr_u32(off + 0U, i); // slot = i
        wr_u64(off + 4U, 1001ULL + i);
        wr_u32(off + 12U, 1U);
        buf[off + 28U] = 1U; // grown_count = 1
        buf[off + 29U] = 35U; // bound_rad = 3.5
        off += cc::kWireStructEntHdrBytes;
        // 1 Core segment (24 B)
        buf[off + 0U] = static_cast<uint8_t>(static_cast<int8_t>(-1));
        buf[off + 1U] = 0U; // Core
        buf[off + 4U] = 255U;
        buf[off + 7U] = 90U; // length
        buf[off + 8U] = 80U; // rx
        buf[off + 9U] = 80U; // ry
        off += cc::kWireSegBytes;
    }

    wr_u32(off, kNearTestCount); off += 4U; // kin_cnt = 3
    const float near_xy[3][2] = {{500.0f, 500.0f}, {500.0f, 3200.0f}, {800.0f, 3200.0f}};
    for (uint32_t i = 0; i < kNearTestCount; ++i) {
        wr_u32(off + 0U, i);
        wr_f32(off + 4U, near_xy[i][0]);
        wr_f32(off + 8U, near_xy[i][1]);
        wr_f32(off + 12U, 20.0f);
        buf[off + 30U] = 200U;
        buf[off + 31U] = 100U;
        buf[off + 32U] = 50U;
        // Give entity [1] the Spore flag (bit 3 = 8) so we can verify spore bit in LOD2 macro output
        buf[off + 34U] = (i == 1U) ? 0x09U : 0x01U;
        buf[off + 35U] = 255U;
        off += cc::kWireNearKinBytes;
    }

    wr_u32(off, kTotalMacro); off += 4U; // macro_cnt = 105,000
    for (uint32_t i = 0; i < kTotalMacro; ++i) {
        const bool inside = (i < kInFrustumMacro);
        const float mx = inside ? (200.0f + static_cast<float>(i % 1600U)) : (12000.0f + static_cast<float>(i % 4000U));
        const float my = inside ? (200.0f + static_cast<float>((i / 1600U) * 40U)) : (12000.0f + static_cast<float>((i % 3000U)));
        const uint16_t xq = static_cast<uint16_t>(std::lround((mx / 16384.0f) * 65535.0f));
        const uint16_t yq = static_cast<uint16_t>(std::lround((my / 16384.0f) * 65535.0f));
        const uint16_t z11_yaw5 = static_cast<uint16_t>(300U | ((i & 31U) << 11U));
        const uint16_t rgb_rad_dorm = static_cast<uint16_t>(0x0A53U | ((i & 7U) << 12U));
        wr_u16(off + 0U, xq);
        wr_u16(off + 2U, yq);
        wr_u16(off + 4U, z11_yaw5);
        wr_u16(off + 6U, rgb_rad_dorm);
        off += cc::kWireMacroBytes;
    }
    // Sections D..H = 0
    for (int s = 0; s < 5; ++s) {
        wr_u32(off, 0U);
        off += 4U;
    }
    CC_CHECK_EQ(off, pkt_size);
    CC_CHECK_EQ(cc_wasm_ingest_packet(static_cast<uint32_t>(pkt_size), 100.0), kWasmIngestFrameDelta);

    // 1) Frustum covering [0..4000] x [0..4000] from cam(500, 500, 500):
    //    - 60,000 macro inside + 1 LOD2-folded Near entity [1] = 60,001 macro instances!
    //    - 45,000 off-screen macro entities at [12000..16000] MUST be culled!
    //    - Near entities [0] (close) and [2] (selected, even though dist >= 2200!) emit 2 Core organs total!
    const auto vp_local = build_topdown_ortho_vp(2000.0f, 2000.0f, 2000.0f, 2000.0f, 1200.0f);
    const float eye[3] = {500.0f, 500.0f, 500.0f};
    cc_wasm_build_frame(
        100.0, vp_local.data(), eye, 0.5f, kWasmQualityPixel2x, 0U,
        static_cast<uint32_t>(selected_id & 0xFFFFFFFFULL),
        static_cast<uint32_t>(selected_id >> 32U)
    );

    const WasmFrameDescriptor* desc = cc_wasm_get_frame_desc();
    CC_CHECK_EQ(desc->organ_total_count, 2U);
    CC_CHECK_EQ(desc->organ_counts[0], 2U);
    CC_CHECK_EQ(desc->macro_count, kInFrustumMacro + 1U);

    // Verify LOD2-folded Near entity [1] is first in macro_inst_buf (with spore bit 21 set)
    CC_CHECK_NEAR(desc->macro_inst_ptr[0], 500.0f, 1e-3f);
    CC_CHECK_NEAR(desc->macro_inst_ptr[1], 3200.0f, 1e-3f);
    CC_CHECK_NEAR(desc->macro_inst_ptr[2], 20.0f, 1e-3f);
    const uint32_t folded_packed = read_u32_f(desc->macro_inst_ptr + 3);
    CC_CHECK((folded_packed & (1U << 21U)) != 0U); // spore bit set for LOD2-folded Near entity

    // Verify selected Near entity [2] stayed in organ_inst_buf with isSelected bit (bit 6 of uvec2.y)
    bool saw_selected_organ = false;
    for (uint32_t i = 0; i < desc->organ_total_count; ++i) {
        const float* inst = desc->organ_inst_ptr + i * 12U;
        const uint32_t wy = read_u32_f(inst + 11);
        if ((wy & (1U << 6U)) != 0U) {
            saw_selected_organ = true;
            // inst[0..2] is Core joint_pos (x - 0.5*len, y, z); midpoint is x = 800.0f
            CC_CHECK_NEAR(inst[0] + inst[3] * 0.5f, 800.0f, 0.05f);
            CC_CHECK_NEAR(inst[1], 3200.0f, 0.05f);
        }
    }
    CC_CHECK(saw_selected_organ);

    // 2) Full-world frustum: verify >100,000 macro instances are emitted cleanly with zero overflow!
    const auto vp_world = build_topdown_ortho_vp(8192.0f, 8192.0f, 9000.0f, 9000.0f, 1500.0f);
    cc_wasm_build_frame(
        100.0, vp_world.data(), eye, 0.1f, kWasmQualityPixel2x, 0U,
        static_cast<uint32_t>(selected_id & 0xFFFFFFFFULL),
        static_cast<uint32_t>(selected_id >> 32U)
    );
    CC_CHECK_EQ(desc->macro_count, kTotalMacro + 1U);
    CC_CHECK(desc->macro_count > 100000U);
}

void test_cpp_fk_parity_against_morphology() {
    // Build a custom multi-segment bilateral creature with wire-exact lengths/attach_u
    // exercising Core, Mouth (1), Eye (5), Muscle bilateral limbs (gp_channel=2),
    // centerline tail (gp_channel=1, rudder_yaw at attach_yaw=pi), and Wing (12).
    cc::BodyBlueprint raw{};
    raw.bilateral_symmetry = true;
    auto seg_len = [](uint32_t q) { return (static_cast<float>(q) / 255.0f) * cc::kWireSegLenMax; };
    auto seg_rad = [](uint32_t q) { return (static_cast<float>(q) / 255.0f) * cc::kWireSegRadMax; };
    auto attach_u = [](uint32_t q) { return static_cast<float>(q) / 255.0f; };

    cc::SegmentGene core{};
    core.parent_idx = -1;
    core.type = cc::OrganType::Core;
    core.length = seg_len(102U); // 5.60 exact
    core.radius_x = seg_rad(90U);
    core.radius_y = seg_rad(85U);
    raw.segments[0] = core;

    cc::SegmentGene mouth{};
    mouth.parent_idx = 0;
    mouth.type = cc::OrganType::Mouth;
    mouth.attach_u = attach_u(255U); // 1.0 exact
    mouth.attach_yaw = 0.0f;
    mouth.attach_pitch = 0.05f;
    mouth.length = seg_len(51U); // 2.80 exact
    mouth.radius_x = seg_rad(60U);
    mouth.radius_y = seg_rad(55U);
    mouth.rest_pitch = -0.10f;
    raw.segments[1] = mouth;

    cc::SegmentGene eye_seg{};
    eye_seg.parent_idx = 0;
    eye_seg.type = cc::OrganType::Eye;
    eye_seg.attach_u = attach_u(204U); // 0.8 exact
    eye_seg.attach_yaw = 0.45f;
    eye_seg.attach_pitch = 0.20f;
    eye_seg.length = seg_len(36U);
    eye_seg.radius_x = seg_rad(35U);
    eye_seg.radius_y = seg_rad(35U);
    raw.segments[2] = eye_seg;

    cc::SegmentGene limb{};
    limb.parent_idx = 0;
    limb.type = cc::OrganType::Muscle;
    limb.attach_u = attach_u(153U); // 0.6 exact
    limb.attach_yaw = 1.25f;
    limb.attach_pitch = -0.20f;
    limb.length = seg_len(85U);
    limb.radius_x = seg_rad(45U);
    limb.radius_y = seg_rad(45U);
    limb.rest_pitch = -0.25f;
    limb.rest_yaw = 0.12f;
    limb.cpg_amp_pitch = 0.40f;
    limb.cpg_amp_yaw = 0.50f;
    limb.cpg_freq_mult = 1.60f;      // 102/255 * 4.0 exact on wire
    limb.cpg_phase = 0.35f;
    limb.cpg_mirror_phase = cc::kPi;
    limb.cpg_water_scale = 1.50f;    // 153/255 * 2.5 exact on wire
    limb.gp_channel = 2U;
    raw.segments[3] = limb;

    cc::SegmentGene wing{};
    wing.parent_idx = 0;
    wing.type = cc::OrganType::Wing;
    wing.attach_u = attach_u(153U);
    wing.attach_yaw = 1.40f;
    wing.attach_pitch = 0.30f;
    wing.length = seg_len(110U);
    wing.radius_x = seg_rad(100U);
    wing.radius_y = seg_rad(25U);
    wing.cpg_amp_pitch = 0.55f;
    wing.cpg_freq_mult = 2.40f;      // 153/255 * 4.0 exact on wire
    wing.cpg_water_scale = 0.50f;    // 51/255 * 2.5 exact on wire
    wing.gp_channel = 0U;
    raw.segments[4] = wing;

    cc::SegmentGene tail{};
    tail.parent_idx = 0;
    tail.type = cc::OrganType::Spike;
    tail.attach_u = attach_u(0U); // 0.0 exact
    tail.attach_yaw = cc::kPi;     // centerline posterior -> triggers rudder_yaw
    tail.attach_pitch = 0.05f;
    tail.length = seg_len(95U);
    tail.radius_x = seg_rad(45U);
    tail.radius_y = seg_rad(45U);
    tail.rest_pitch = 0.10f;
    tail.cpg_amp_yaw = 0.60f;
    tail.cpg_freq_mult = 0.80f;      // 51/255 * 4.0 exact on wire
    tail.cpg_water_scale = 1.50f;    // 153/255 * 2.5 exact on wire
    tail.gp_channel = 1U;
    raw.segments[5] = tail;
    raw.count = 6U;

    const cc::BodyBlueprint bp = cc::sanitize_blueprint(raw);
    CC_CHECK_EQ(bp.count, 9U); // Core + Mouth + 2 Eyes + 2 Limbs + 2 Wings + Tail

    for (int env_pass = 0; env_pass < 2; ++env_pass) {
        const bool submerged = (env_pass == 1);
        CC_CHECK_EQ(cc_wasm_init(131072U), 1);

        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 32;
        cfg.grid_height = 32;
        cfg.initial_entities = 0;
        cfg.max_entities = 32;
        cfg.initial_micro_fauna = 0;
        cfg.enable_ecology = false;
        cfg.sea_level = submerged ? 0.90f : 0.15f;
        cfg.terrain_height_scale = 100.0f;
        cfg.rock_threshold = 2.0f;
        cfg.erosion_droplets = 0;
        cfg.num_threads = 1;
        cc::Simulation sim(cfg);

        cc::EntitySpawnDesc desc{};
        desc.x = 256.0f;
        desc.y = 256.0f;
        desc.z = submerged ? 10.0f : 120.0f;
        desc.yaw = 0.73f;
        desc.pitch = -0.18f;
        desc.roll = 0.27f;
        desc.use_blueprint = true;
        desc.blueprint = bp;
        desc.traits = cc::make_sky_glider_traits();
        desc.initial_energy_ratio = 0.9f;
        desc.flags = static_cast<uint8_t>(cc::kEntityFlagAlive | cc::kEntityFlagManualControl);

        const cc::EntityHandle h = sim.spawn_entity(desc);
        CC_CHECK(h.is_valid());
        const uint32_t idx = sim.entities().resolve_dense(h);
        CC_CHECK(idx != cc::EntityHandle::kInvalidSlot);

        auto& pool = sim.entities_mut();
        pool.gait_phase[idx] = 1234.5f; // Large phase tests Cody-Waite 2pi reduction
        pool.actuators[idx].gait_drive = 0.75f;
        pool.actuators[idx].turn = -0.45f;
        pool.actuators[idx].pitch_jump = 0.50f;
        pool.actuators[idx].limb_action = -0.60f;

        CC_CHECK_EQ(ingest_vec(cc::encode_world_init(sim, 1U), 0.0), kWasmIngestWorldInit);
        const auto snap = cc::capture_frame_snapshot(sim, 1U, true, false, 10, 60.0f, false);
        cc::DeltaEncoderState enc;
        const auto kf = enc.encode_delta(snap, true);
        CC_CHECK_EQ(ingest_vec(kf, 10.0), kWasmIngestFrameDelta);

        const auto vp = build_topdown_ortho_vp(256.0f, 256.0f, 400.0f, 400.0f, 500.0f);
        const float eye[3] = {256.0f, 256.0f, 300.0f};
        cc_wasm_build_frame(10.0, vp.data(), eye, 1.0f, kWasmQualityPixel2x, 0U, 0U, 0U);

        const WasmFrameDescriptor* fdesc = cc_wasm_get_frame_desc();
        // 9 segments; 2 Eyes each emit stalk (mesh 0) + eyeball (mesh 1) => 11 organ instances
        CC_CHECK_EQ(fdesc->organ_total_count, 11U);

        // Compute C++ reference poses using morphology.cpp::evaluate_segment_poses()
        cc::BodyState ref_body = pool.body[idx];
        cc::SegmentWorldWorkspace ref_world{};
        const cc::Vec3 root_pos{pool.x[idx], pool.y[idx], pool.z[idx]};
        const cc::Quat root_q = cc::Quat::from_euler_yxz(pool.yaw[idx], pool.pitch[idx], pool.roll[idx]);
        const float water_blend = submerged ? 1.0f : 0.0f;
        cc::evaluate_segment_poses(
            ref_body, bp, root_pos, root_q,
            pool.gait_phase[idx],
            pool.actuators[idx].gait_drive,
            pool.actuators[idx].turn,
            pool.actuators[idx].pitch_jump,
            pool.actuators[idx].limb_action,
            water_blend,
            0.0f, &ref_world, false
        );

        // Verify every segment k in bp matches an emitted organ instance within 1e-2
        for (uint32_t k = 0; k < bp.count; ++k) {
            const cc::SegmentGene& sg = bp.segments[k];
            uint32_t target_mesh = 0U;
            if (sg.type == cc::OrganType::Mouth) target_mesh = 6U;
            else if (sg.type == cc::OrganType::Spike) target_mesh = 2U;
            else if (sg.type == cc::OrganType::Wing) target_mesh = 5U;
            else if (sg.type == cc::OrganType::Eye) target_mesh = 0U; // eye stalk has exact joint_pos & orient

            const uint32_t m_off = fdesc->organ_offsets[target_mesh];
            const uint32_t m_cnt = fdesc->organ_counts[target_mesh];
            CC_CHECK(m_cnt >= 1U);

            float best_match_err = 1e9f;
            float best_pos_err = 1e9f;
            float best_q_dot = 0.0f;
            const cc::Vec3 ref_dir = ref_world[k].tip_pos - ref_world[k].joint_pos;
            for (uint32_t j = 0; j < m_cnt; ++j) {
                const float* inst = fdesc->organ_inst_ptr + (m_off + j) * 12U;
                const float dx = inst[0] - ref_world[k].joint_pos.x;
                const float dy = inst[1] - ref_world[k].joint_pos.y;
                const float dz = inst[2] - ref_world[k].joint_pos.z;
                const float pos_err = std::sqrt(dx * dx + dy * dy + dz * dz);

                // Disambiguate bilateral siblings at identical attachment points via forward vector tip direction
                const cc::Quat iq{inst[7], inst[4], inst[5], inst[6]};
                const cc::Vec3 inst_tip_vec = iq.forward() * sg.length;
                const float tx = inst_tip_vec.x - ref_dir.x;
                const float ty = inst_tip_vec.y - ref_dir.y;
                const float tz = inst_tip_vec.z - ref_dir.z;
                const float dir_err = std::sqrt(tx * tx + ty * ty + tz * tz);
                const float total_err = pos_err + dir_err;

                if (total_err < best_match_err) {
                    best_match_err = total_err;
                    best_pos_err = pos_err;
                    best_q_dot = std::abs(
                        inst[4] * ref_world[k].world_orient.x +
                        inst[5] * ref_world[k].world_orient.y +
                        inst[6] * ref_world[k].world_orient.z +
                        inst[7] * ref_world[k].world_orient.w
                    );
                }
            }
            CC_CHECK_NEAR(best_pos_err, 0.0f, 1e-2f);
            CC_CHECK_NEAR(best_q_dot, 1.0f, 2e-3f);
        }
    }
}

void test_terrain_chunks_lod_dirty_and_raycasting() {
    CC_CHECK_EQ(cc_wasm_init(131072U), 1);

    cc::WorldConfig cfg{};
    cfg.world_width = 1024.0f;
    cfg.world_height = 1024.0f;
    cfg.grid_width = 128;
    cfg.grid_height = 128;
    cfg.initial_entities = 0;
    cfg.max_entities = 16;
    cfg.initial_micro_fauna = 0;
    cfg.sea_level = 0.30f;
    cfg.terrain_height_scale = 200.0f;
    cfg.erosion_droplets = 0;
    cfg.topology = cc::Topology::Bounded;
    cfg.num_threads = 1;

    cc::Simulation sim(cfg);
    CC_CHECK_EQ(ingest_vec(cc::encode_world_init(sim, 1U), 0.0), kWasmIngestWorldInit);

    const WasmFrameDescriptor* desc = cc_wasm_get_frame_desc();
    CC_CHECK_EQ(desc->terrain_chunk_cols, 2U);
    CC_CHECK_EQ(desc->terrain_chunk_rows, 2U);

    // All 4 chunks start dirty; out-of-bounds returns 0
    for (uint32_t cy = 0; cy < 2; ++cy) {
        for (uint32_t cx = 0; cx < 2; ++cx) {
            CC_CHECK_EQ(cc_wasm_is_terrain_chunk_dirty(cx, cy), 1);
        }
    }
    CC_CHECK_EQ(cc_wasm_is_terrain_chunk_dirty(2U, 0U), 0);

    // Build chunk (0, 0) at LOD 0, 1, 2 -> vertex counts strictly decrease & clear dirty flag
    const uint32_t vcnt0 = cc_wasm_build_terrain_chunk_mesh(0U, 0U, 0U);
    CC_CHECK_EQ(cc_wasm_is_terrain_chunk_dirty(0U, 0U), 0);
    CC_CHECK_EQ(cc_wasm_is_terrain_chunk_dirty(1U, 1U), 1);

    const uint32_t vcnt1 = cc_wasm_build_terrain_chunk_mesh(0U, 0U, 1U);
    const uint32_t vcnt2 = cc_wasm_build_terrain_chunk_mesh(0U, 0U, 2U);
    CC_CHECK(vcnt0 > vcnt1);
    CC_CHECK(vcnt1 > vcnt2);
    CC_CHECK(vcnt2 > 0U);
    CC_CHECK_EQ(vcnt0 % 6U, 0U);
    CC_CHECK_EQ(vcnt1 % 6U, 0U);
    CC_CHECK_EQ(vcnt2 % 6U, 0U);
    CC_CHECK(vcnt0 <= kWasmMaxTerrainChunkVerts);

    // Verify finite terrain vertex positions within world bounds
    for (uint32_t v = 0; v < vcnt2; ++v) {
        const float* vp = desc->terrain_chunk_vert_ptr + v * 5U;
        CC_CHECK(std::isfinite(vp[0]) && vp[0] >= 0.0f && vp[0] <= 1024.0f);
        CC_CHECK(std::isfinite(vp[1]) && vp[1] >= 0.0f && vp[1] <= 1024.0f);
        CC_CHECK(std::isfinite(vp[2]) && vp[2] >= 0.0f && vp[2] <= 220.0f);
    }

    // Clear chunk (1, 1) dirty flag, then sculpt inside chunk (0, 0) far from (1, 1) -> only (0, 0) re-dirties!
    CC_CHECK(cc_wasm_build_terrain_chunk_mesh(1U, 1U, 2U) > 0U);
    CC_CHECK_EQ(cc_wasm_is_terrain_chunk_dirty(1U, 1U), 0);

    CC_CHECK(sim.apply_terrain_sculpt_brush(160.0f, 160.0f, 32.0f, 35.0f) > 0U);
    cc::TerrainDirtyRect drect{};
    CC_CHECK(sim.fields_mut().consume_dirty_rect(drect));
    CC_CHECK_EQ(ingest_vec(cc::encode_terrain_patch(sim, drect), 20.0), kWasmIngestTerrainPatch);
    CC_CHECK_EQ(cc_wasm_is_terrain_chunk_dirty(0U, 0U), 1);
    CC_CHECK_EQ(cc_wasm_is_terrain_chunk_dirty(1U, 1U), 0);

    // Sample height parity against FieldGrid::sample_height()
    const float h_sim = sim.fields().sample_height(160.0f, 160.0f);
    const float h_wasm = cc_wasm_sample_height(160.0f, 160.0f);
    CC_CHECK_NEAR(h_wasm, h_sim, 0.1f);

    // Raycast hit & miss accuracy
    float hit4[4] = {};
    CC_CHECK_EQ(cc_wasm_raycast_terrain(160.0f, 160.0f, 400.0f, 0.0f, 0.0f, -1.0f, hit4), 1);
    CC_CHECK_NEAR(hit4[0], 160.0f, 1.0f);
    CC_CHECK_NEAR(hit4[1], 160.0f, 1.0f);
    CC_CHECK_NEAR(hit4[2], h_wasm, 0.5f);
    CC_CHECK_NEAR(hit4[3], 1.0f, 1e-4f);

    // Upward ray above terrain must miss
    CC_CHECK_EQ(cc_wasm_raycast_terrain(160.0f, 160.0f, 400.0f, 0.0f, 0.0f, 1.0f, hit4), 0);

    // Bounded ray completely outside world XY pointing away must miss
    CC_CHECK_EQ(cc_wasm_raycast_terrain(2000.0f, 2000.0f, 400.0f, 1.0f, 0.0f, 0.0f, hit4), 0);
}

void test_dynamic_slot_cap_and_extreme_float_safety() {
    // 1. Dynamic slot_cap expansion from WORLD_INIT[84..87] (max_entities = 262144)
    CC_CHECK_EQ(cc_wasm_init(131072U), 1);

    cc::WorldConfig cfg{};
    cfg.world_width = 512.0f;
    cfg.world_height = 512.0f;
    cfg.grid_width = 32;
    cfg.grid_height = 32;
    cfg.initial_entities = 0;
    cfg.max_entities = 262144U;
    cfg.initial_micro_fauna = 0;
    cfg.erosion_droplets = 0;
    cfg.num_threads = 1;
    cc::Simulation sim(cfg);

    const auto wi = cc::encode_world_init(sim, 1U);
    CC_CHECK_EQ(ingest_vec(wi, 10.0), kWasmIngestWorldInit);

    cc::FrameSnapshot snap{};
    snap.tick = 1ULL;
    snap.world_epoch = 1U;
    snap.paused = true;
    snap.world_width = 512.0f;
    snap.world_height = 512.0f;
    snap.max_z_wire = 200.0f;
    snap.slot_capacity = 262144U;

    cc::SnapshotEntity e_hi{};
    e_hi.slot = 200000U;
    e_hi.id = 987654ULL;
    e_hi.species_id = 1U;
    e_hi.struct_hash = 42U;
    e_hi.x = 123.0f;
    e_hi.y = 234.0f;
    e_hi.z = 45.0f;
    e_hi.gait_phase = 1.0f;
    e_hi.grown_count = 1U;
    e_hi.segment_offset = 0U;
    snap.entities.push_back(e_hi);
    snap.segments.push_back(cc::SnapshotSegment{});

    // Also include an entity with extreme finite floats (1e30f / -1e30f) inside the expanded pool
    cc::SnapshotEntity e_ext1{};
    e_ext1.slot = 200001U;
    e_ext1.id = 987655ULL;
    e_ext1.species_id = 1U;
    e_ext1.struct_hash = 43U;
    e_ext1.x = 1e30f;
    e_ext1.y = -1e30f;
    e_ext1.z = 1e30f;
    e_ext1.gait_phase = 1e30f;
    e_ext1.grown_count = 1U;
    e_ext1.segment_offset = 1U;
    snap.entities.push_back(e_ext1);
    snap.segments.push_back(cc::SnapshotSegment{});

    cc::SnapshotEntity e_ext2{};
    e_ext2.slot = 200002U;
    e_ext2.id = 987656ULL;
    e_ext2.species_id = 1U;
    e_ext2.struct_hash = 44U;
    e_ext2.x = 256.0f;
    e_ext2.y = 256.0f;
    e_ext2.z = 30.0f;
    e_ext2.gait_phase = 1e30f;
    e_ext2.grown_count = 1U;
    e_ext2.segment_offset = 2U;
    snap.entities.push_back(e_ext2);
    snap.segments.push_back(cc::SnapshotSegment{});

    cc::DeltaEncoderState enc;
    const auto delta = enc.encode_delta(snap, true);
    CC_CHECK_EQ(ingest_vec(delta, 20.0), kWasmIngestFrameDelta);

    float pose7[7] = {};
    CC_CHECK_EQ(cc_wasm_get_entity_pose(
        static_cast<uint32_t>(e_hi.id & 0xFFFFFFFFULL),
        static_cast<uint32_t>(e_hi.id >> 32U),
        20.0, pose7
    ), 1);
    CC_CHECK_NEAR(pose7[0], 123.0f, 1e-3f);
    CC_CHECK_NEAR(pose7[1], 234.0f, 1e-3f);
    CC_CHECK_NEAR(pose7[2], 45.0f, 1e-3f);

    // 2. Extreme finite float safety (1e30f / -1e30f) under ASan/UBSan (-fsanitize=float-cast-overflow)
    CC_CHECK(std::isfinite(cc_wasm_sample_height(1e30f, -1e30f)));
    CC_CHECK(std::isfinite(cc_wasm_sample_height(-1e30f, 1e30f)));

    float hit4[4] = {};
    (void)cc_wasm_raycast_terrain(1e30f, -1e30f, 500.0f, 0.0f, 0.0f, -1.0f, hit4);
    (void)cc_wasm_raycast_terrain(100.0f, 100.0f, 1e30f, 0.0f, 0.0f, -1.0f, hit4);

    const auto vp = build_topdown_ortho_vp(256.0f, 256.0f, 400.0f, 400.0f, 1000.0f);
    const float ext_eye[3] = {1e30f, -1e30f, 500.0f};
    cc_wasm_set_brush_state(1, 1e30f, -1e30f, 64.0f, 0xFF00FF00U);
    cc_wasm_build_frame(20.0, vp.data(), ext_eye, 0.5f, kWasmQualityPixel2x, 0U, 0U, 0U);

    const float norm_eye[3] = {256.0f, 256.0f, 500.0f};
    cc_wasm_build_frame(20.0, vp.data(), norm_eye, 0.5f, kWasmQualityPixel2x, 0U, 0U, 0U);
    const WasmFrameDescriptor* fdesc = cc_wasm_get_frame_desc();
    CC_CHECK(fdesc->organ_total_count >= 1U);
    for (uint32_t i = 0; i < fdesc->organ_total_count; ++i) {
        const float* inst = fdesc->organ_inst_ptr + i * 12U;
        for (int f = 0; f < 10; ++f) {
            CC_CHECK(std::isfinite(inst[f]));
        }
    }
}

void test_init_clamps_quality_overlays_toroidal_raycast_and_interp() {
    // 1. cc_wasm_init low/high slot_cap clamps [kWasmMinSlotCap, kWasmMaxSlotCap] + cc_wasm_get_last_error
    {
        auto test_slot_bound = [](uint32_t init_req, uint32_t valid_slot, uint32_t oob_slot) {
            CC_CHECK_EQ(cc_wasm_init(init_req), 1);
            CC_CHECK_EQ(cc_wasm_get_last_error(), 0);

            cc::WorldConfig cfg{};
            cfg.world_width = 512.0f;
            cfg.world_height = 512.0f;
            cfg.grid_width = 16;
            cfg.grid_height = 16;
            cfg.initial_entities = 0;
            cfg.max_entities = 64; // < kWasmMinSlotCap so init's clamped slot_cap is preserved
            cfg.initial_micro_fauna = 0;
            cfg.erosion_droplets = 0;
            cfg.num_threads = 1;
            cc::Simulation sim(cfg);
            CC_CHECK_EQ(ingest_vec(cc::encode_world_init(sim, 1U), 0.0), kWasmIngestWorldInit);

            cc::FrameSnapshot snap{};
            snap.tick = 1ULL;
            snap.world_epoch = 1U;
            snap.paused = true;
            snap.world_width = 512.0f;
            snap.world_height = 512.0f;
            snap.max_z_wire = 200.0f;
            snap.slot_capacity = oob_slot + 1U;

            cc::SnapshotEntity e_ok{};
            e_ok.slot = valid_slot;
            e_ok.id = 5001ULL;
            e_ok.species_id = 1U;
            e_ok.x = 100.0f;
            e_ok.y = 100.0f;
            e_ok.z = 20.0f;
            e_ok.grown_count = 1U;
            e_ok.segment_offset = 0U;
            snap.entities.push_back(e_ok);
            snap.segments.push_back(cc::SnapshotSegment{});

            cc::SnapshotEntity e_oob = e_ok;
            e_oob.slot = oob_slot;
            e_oob.id = 5002ULL;
            e_oob.segment_offset = 1U;
            snap.entities.push_back(e_oob);
            snap.segments.push_back(cc::SnapshotSegment{});

            cc::DeltaEncoderState enc;
            CC_CHECK_EQ(ingest_vec(enc.encode_delta(snap, true), 10.0), kWasmIngestFrameDelta);

            float pose7[7] = {};
            CC_CHECK_EQ(cc_wasm_get_entity_pose(5001U, 0U, 10.0, pose7), 1);
            CC_CHECK_EQ(cc_wasm_get_entity_pose(5002U, 0U, 10.0, pose7), 0);
        };

        test_slot_bound(100U, kWasmMinSlotCap - 1U, kWasmMinSlotCap);
        test_slot_bound(500000U, kWasmMaxSlotCap - 1U, kWasmMaxSlotCap);
    }

    // 2. Quality modes (Pixel3x vs Crisp1x) & field overlay flags (Biome/Nutrient/Temp/Phero/Flow)
    {
        CC_CHECK_EQ(cc_wasm_init(131072U), 1);

        cc::WorldConfig cfg{};
        cfg.world_width = 2048.0f;
        cfg.world_height = 2048.0f;
        cfg.grid_width = 64;
        cfg.grid_height = 64;
        cfg.initial_entities = 0;
        cfg.max_entities = 64;
        cfg.initial_micro_fauna = 240;
        cfg.max_micro_fauna = 512;
        cfg.map_preset = cc::MapPreset::RiverDelta;
        cfg.biome_target = cc::BiomeTarget::Forest;
        cfg.weather_mode = cc::WeatherMode::PinnedRain;
        cfg.weather_intensity = 1.5f;
        cfg.current_strength = 35.0f;
        cfg.sea_level = 0.25f;
        cfg.terrain_height_scale = 180.0f;
        cfg.erosion_droplets = 0;
        cfg.num_threads = 1;

        cc::Simulation sim(cfg);
        (void)sim.fields_mut().apply_plant_brush(1024.0f, 1024.0f, 900.0f, 1.5f);
        (void)sim.fields_mut().apply_nutrient_brush(1024.0f, 1024.0f, 400.0f, 2.0f);
        (void)sim.fields_mut().apply_pheromone_brush(0, 1024.0f, 1024.0f, 400.0f, 1.2f);
        sim.step();

        CC_CHECK_EQ(ingest_vec(cc::encode_world_init(sim, 1U), 0.0), kWasmIngestWorldInit);
        const uint8_t all_eco_phero = static_cast<uint8_t>(
            cc::kFieldLayerPlant | cc::kFieldLayerNutrient | cc::kFieldLayerDetritus |
            cc::kFieldLayerTemperature | cc::kFieldLayerPhero0 | cc::kFieldLayerPhero1 | cc::kFieldLayerPhero2
        );
        CC_CHECK_EQ(ingest_vec(cc::encode_field_snapshot(sim, all_eco_phero), 10.0), kWasmIngestFieldSnapshot);

        const WasmFrameDescriptor* desc = cc_wasm_get_frame_desc();
        CC_CHECK((desc->tex_dirty_mask & (kWasmTexDirtyEco | kWasmTexDirtyPhero)) ==
                 (kWasmTexDirtyEco | kWasmTexDirtyPhero));

        uint32_t ew = 0U, eh = 0U, pw = 0U, ph = 0U;
        const uint8_t* eco = cc_wasm_get_eco_rgba_ptr(&ew, &eh);
        const uint8_t* phero = cc_wasm_get_phero_rgba_ptr(&pw, &ph);
        CC_CHECK(eco != nullptr && ew == 64U && eh == 64U);
        CC_CHECK(phero != nullptr && pw == 64U && ph == 64U);
        bool has_eco_nonzero = false, has_phero_nonzero = false;
        for (uint32_t i = 0; i < ew * eh; ++i) {
            if (eco[i * 4U] > 0U || eco[i * 4U + 1U] > 0U) has_eco_nonzero = true;
            if (phero[i * 4U] > 0U) has_phero_nonzero = true;
        }
        CC_CHECK(has_eco_nonzero);
        CC_CHECK(has_phero_nonzero);

        const auto snap = cc::capture_frame_snapshot(sim, 1U, false, false, 10, 60.0f, false);
        cc::DeltaEncoderState enc;
        CC_CHECK_EQ(ingest_vec(enc.encode_delta(snap, true), 20.0), kWasmIngestFrameDelta);

        const auto vp = build_topdown_ortho_vp(1024.0f, 1024.0f, 1400.0f, 1400.0f, 1200.0f);
        const float eye[3] = {1024.0f, 1024.0f, 600.0f};
        const uint32_t ov_flags = kWasmOverlayBiome | kWasmOverlayNutrient | kWasmOverlayTemp |
                                  kWasmOverlayPhero | kWasmOverlayFlow;

        cc_wasm_build_frame(20.0, vp.data(), eye, 0.5f, kWasmQualityPixel3x, ov_flags, 0U, 0U);
        uint32_t flora_3x = 0U;
        for (uint32_t k = 0U; k < kWasmFloraBucketCount; ++k) flora_3x += desc->flora_counts[k];
        const uint32_t micro_3x = desc->micro_count;
        const uint32_t lines_3x_flow = desc->line_vert_count;

        cc_wasm_build_frame(20.0, vp.data(), eye, 0.5f, kWasmQualityCrisp1x, ov_flags, 0U, 0U);
        uint32_t flora_1x = 0U;
        for (uint32_t k = 0U; k < kWasmFloraBucketCount; ++k) flora_1x += desc->flora_counts[k];
        const uint32_t micro_1x = desc->micro_count;
        const uint32_t lines_1x_flow = desc->line_vert_count;

        cc_wasm_build_frame(20.0, vp.data(), eye, 0.5f, kWasmQualityCrisp1x, 0U, 0U, 0U);
        const uint32_t lines_1x_noflow = desc->line_vert_count;

        CC_CHECK(flora_1x > 0U);
        CC_CHECK(flora_1x >= flora_3x);
        CC_CHECK(micro_1x >= micro_3x);
        CC_CHECK(lines_1x_flow > lines_3x_flow);   // Crisp1x emits more rain streaks (680 vs 460)
        CC_CHECK(lines_1x_flow > lines_1x_noflow); // kWasmOverlayFlow emits river/current vectors
    }

    // 3. Toroidal cc_wasm_raycast_terrain & Bounded sea-level fallback
    {
        CC_CHECK_EQ(cc_wasm_init(131072U), 1);

        cc::WorldConfig tcfg{};
        tcfg.topology = cc::Topology::Toroidal;
        tcfg.world_width = 512.0f;
        tcfg.world_height = 512.0f;
        tcfg.grid_width = 32;
        tcfg.grid_height = 32;
        tcfg.sea_level = 0.05f;
        tcfg.terrain_height_scale = 120.0f;
        tcfg.initial_entities = 0;
        tcfg.max_entities = 16;
        tcfg.initial_micro_fauna = 0;
        tcfg.erosion_droplets = 0;
        tcfg.num_threads = 1;
        cc::Simulation tsim(tcfg);
        CC_CHECK_EQ(ingest_vec(cc::encode_world_init(tsim, 1U), 0.0), kWasmIngestWorldInit);

        // Ray outside [0, 512] wraps toroidally onto terrain
        float hit4[4] = {};
        const float expected_h = cc_wasm_sample_height(-100.0f, 600.0f);
        CC_CHECK_EQ(cc_wasm_raycast_terrain(-100.0f, 600.0f, 400.0f, 0.0f, 0.0f, -1.0f, hit4), 1);
        CC_CHECK_NEAR(hit4[0], -100.0f, 0.5f);
        CC_CHECK_NEAR(hit4[1], 600.0f, 0.5f);
        CC_CHECK_NEAR(hit4[2], expected_h, 0.5f);
        CC_CHECK_NEAR(hit4[3], 1.0f, 1e-4f);

        // Bounded sea-level fallback: ray outside XY bounds hits sea_level_z with hit4[3] == 0.0f
        cc::WorldConfig bcfg = tcfg;
        bcfg.topology = cc::Topology::Bounded;
        bcfg.sea_level = 0.80f;
        bcfg.terrain_height_scale = 100.0f;
        cc::Simulation bsim(bcfg);
        CC_CHECK_EQ(ingest_vec(cc::encode_world_init(bsim, 2U), 0.0), kWasmIngestWorldInit);

        const float sea_z = cc_wasm_get_frame_desc()->sea_level_z;
        CC_CHECK_NEAR(sea_z, 80.0f, 1e-3f);
        CC_CHECK_EQ(cc_wasm_raycast_terrain(-50.0f, 256.0f, 200.0f, 0.0f, 0.0f, -1.0f, hit4), 1);
        CC_CHECK_NEAR(hit4[0], -50.0f, 1e-3f);
        CC_CHECK_NEAR(hit4[1], 256.0f, 1e-3f);
        CC_CHECK_NEAR(hit4[2], sea_z, 1e-3f);
        CC_CHECK_NEAR(hit4[3], 0.0f, 1e-4f);
    }

    // 4. cc_wasm_get_entity_pose temporal interpolation (t = 0, 0.5, 1.0, and paused override)
    {
        CC_CHECK_EQ(cc_wasm_init(131072U), 1);

        cc::WorldConfig cfg{};
        cfg.world_width = 512.0f;
        cfg.world_height = 512.0f;
        cfg.grid_width = 16;
        cfg.grid_height = 16;
        cfg.initial_entities = 0;
        cfg.max_entities = 16;
        cfg.initial_micro_fauna = 0;
        cfg.erosion_droplets = 0;
        cfg.num_threads = 1;
        cc::Simulation sim(cfg);
        CC_CHECK_EQ(ingest_vec(cc::encode_world_init(sim, 1U), 0.0), kWasmIngestWorldInit);

        cc::FrameSnapshot snap{};
        snap.tick = 1ULL;
        snap.world_epoch = 1U;
        snap.paused = false;
        snap.world_width = 512.0f;
        snap.world_height = 512.0f;
        snap.max_z_wire = 200.0f;
        snap.slot_capacity = 16U;

        cc::SnapshotEntity se{};
        se.slot = 0U;
        se.id = 777ULL;
        se.species_id = 1U;
        se.struct_hash = 10U;
        se.x = 100.0f;
        se.y = 100.0f;
        se.z = 20.0f;
        se.yaw_q = 0;
        se.bounding_radius_x10 = 35U;
        se.grown_count = 1U;
        se.segment_offset = 0U;
        snap.entities.push_back(se);
        snap.segments.push_back(cc::SnapshotSegment{});

        cc::DeltaEncoderState enc;
        CC_CHECK_EQ(ingest_vec(enc.encode_delta(snap, true), 100.0), kWasmIngestFrameDelta);

        // Move entity in unpaused Frame 2 at now_ms = 140.0
        // delta_interval_ms updates from 33.3 to 33.3 * 0.7 + 40.0 * 0.3 = 35.31
        snap.tick = 2ULL;
        snap.entities[0].x = 120.0f;
        snap.entities[0].y = 140.0f;
        snap.entities[0].z = 30.0f;
        snap.entities[0].yaw_q = static_cast<int16_t>(std::lround((1.0f / cc::kPi) * 32767.0f));
        CC_CHECK_EQ(ingest_vec(enc.encode_delta(snap, false), 140.0), kWasmIngestFrameDelta);

        constexpr double kInterval = 33.3 * 0.7 + 40.0 * 0.3;
        float pose7[7] = {};

        // t = 0.0 -> previous pose
        CC_CHECK_EQ(cc_wasm_get_entity_pose(777U, 0U, 140.0, pose7), 1);
        CC_CHECK_NEAR(pose7[0], 100.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[1], 100.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[2], 20.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[3], 0.0f, 1e-3f);

        // t = 0.5 -> midpoint
        CC_CHECK_EQ(cc_wasm_get_entity_pose(777U, 0U, 140.0 + 0.5 * kInterval, pose7), 1);
        CC_CHECK_NEAR(pose7[0], 110.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[1], 120.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[2], 25.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[3], 0.5f, 1e-2f);

        // t = 1.0 -> target pose
        CC_CHECK_EQ(cc_wasm_get_entity_pose(777U, 0U, 140.0 + kInterval, pose7), 1);
        CC_CHECK_NEAR(pose7[0], 120.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[1], 140.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[2], 30.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[3], 1.0f, 1e-2f);

        // Paused frame forces t = 1.0 immediately at frame arrival timestamp
        snap.tick = 3ULL;
        snap.paused = true;
        snap.entities[0].x = 132.0f;
        snap.entities[0].y = 152.0f;
        snap.entities[0].z = 36.0f;
        CC_CHECK_EQ(ingest_vec(enc.encode_delta(snap, false), 200.0), kWasmIngestFrameDelta);
        CC_CHECK_EQ(cc_wasm_get_entity_pose(777U, 0U, 200.0, pose7), 1);
        CC_CHECK_NEAR(pose7[0], 132.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[1], 152.0f, 1e-2f);
        CC_CHECK_NEAR(pose7[2], 36.0f, 1e-2f);
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_protocol_v4_round_trip_decode);
    CC_RUN_TEST(test_malformed_and_truncated_packets);
    CC_RUN_TEST(test_100k_capacity_frustum_culling_and_lod2_folding);
    CC_RUN_TEST(test_cpp_fk_parity_against_morphology);
    CC_RUN_TEST(test_terrain_chunks_lod_dirty_and_raycasting);
    CC_RUN_TEST(test_dynamic_slot_cap_and_extreme_float_safety);
    CC_RUN_TEST(test_init_clamps_quality_overlays_toroidal_raycast_and_interp);
    return cc_test::summary("client_core");
}
