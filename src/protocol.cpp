#include "cc/protocol.hpp"
#include "cc/net_utils.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace cc {

namespace {

struct ByteWriter {
    std::vector<uint8_t> buf;
    size_t pos = 0;

    explicit ByteWriter(size_t exact_size) : buf(exact_size, 0U) {}

    inline void u8(uint8_t v) noexcept { buf[pos++] = v; }
    inline void i8(int8_t v) noexcept { buf[pos++] = static_cast<uint8_t>(v); }
    inline void u16(uint16_t v) noexcept {
        buf[pos++] = static_cast<uint8_t>(v & 0xFFU);
        buf[pos++] = static_cast<uint8_t>((v >> 8) & 0xFFU);
    }
    inline void i16(int16_t v) noexcept { u16(static_cast<uint16_t>(v)); }
    inline void u32(uint32_t v) noexcept {
        buf[pos++] = static_cast<uint8_t>(v & 0xFFU);
        buf[pos++] = static_cast<uint8_t>((v >> 8) & 0xFFU);
        buf[pos++] = static_cast<uint8_t>((v >> 16) & 0xFFU);
        buf[pos++] = static_cast<uint8_t>((v >> 24) & 0xFFU);
    }
    inline void u64(uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            buf[pos++] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFULL);
        }
    }
    inline void f32(float v) noexcept {
        if (!std::isfinite(v)) v = 0.0f;
        u32(std::bit_cast<uint32_t>(v));
    }
    inline void bytes(const uint8_t* src, size_t n) noexcept {
        if (n > 0) {
            std::memcpy(buf.data() + pos, src, n);
            pos += n;
        }
    }
};

[[nodiscard]] inline uint8_t quant_u8(float v, float lo, float hi) noexcept {
    if (!std::isfinite(v) || hi <= lo) {
        return 0U;
    }
    const float t = std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
    return static_cast<uint8_t>(std::lround(t * 255.0f));
}

[[nodiscard]] inline uint16_t quant_u16(float v, float lo, float hi) noexcept {
    if (!std::isfinite(v) || hi <= lo) {
        return 0U;
    }
    const float t = std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
    return static_cast<uint16_t>(std::lround(t * 65535.0f));
}

[[nodiscard]] inline int8_t quant_i8(float v, float max_abs) noexcept {
    if (!std::isfinite(v) || max_abs <= 1e-6f) {
        return 0;
    }
    const float t = std::clamp(v / max_abs, -1.0f, 1.0f);
    return static_cast<int8_t>(std::lround(t * 127.0f));
}

[[nodiscard]] inline int16_t quant_angle(float a) noexcept {
    if (!std::isfinite(a)) {
        return 0;
    }
    const float s = std::clamp((wrap_angle(a) / kPi) * 32767.0f, -32767.0f, 32767.0f);
    return static_cast<int16_t>(std::lround(s));
}

[[nodiscard]] inline uint32_t fnv1a_32_mix(uint32_t h, uint32_t v) noexcept {
    h ^= (v & 0xFFU); h *= 16777619U;
    h ^= ((v >> 8) & 0xFFU); h *= 16777619U;
    h ^= ((v >> 16) & 0xFFU); h *= 16777619U;
    h ^= ((v >> 24) & 0xFFU); h *= 16777619U;
    return h;
}

[[nodiscard]] inline double safe_num(double v) noexcept {
    return std::isfinite(v) ? v : 0.0;
}

void write_terrain_layers(ByteWriter& w, const FieldGrid& fg, float elev_max, float max_flow) noexcept {
    const size_t n = static_cast<size_t>(fg.width()) * static_cast<size_t>(fg.height());
    const auto& elev = fg.elevation();
    const auto& biomes = fg.biome();
    const auto& moist = fg.moisture();
    const auto& rflux = fg.river_flux();
    const auto& fvx = fg.flow_vx();
    const auto& fvy = fg.flow_vy();

    for (size_t i = 0; i < n; ++i) {
        w.u16(quant_u16(elev[i], 0.0f, elev_max));
    }
    w.bytes(biomes.data(), n);
    for (size_t i = 0; i < n; ++i) {
        w.u8(quant_u8(moist[i], 0.0f, 1.0f));
    }
    for (size_t i = 0; i < n; ++i) {
        w.u8(quant_u8(rflux[i], 0.0f, 1.0f));
    }
    for (size_t i = 0; i < n; ++i) {
        w.i8(quant_i8(fvx[i], max_flow));
    }
    for (size_t i = 0; i < n; ++i) {
        w.i8(quant_i8(fvy[i], max_flow));
    }
}

[[nodiscard]] float compute_max_flow(const FieldGrid& fg) noexcept {
    const size_t n = static_cast<size_t>(fg.width()) * static_cast<size_t>(fg.height());
    const auto& fvx = fg.flow_vx();
    const auto& fvy = fg.flow_vy();
    float max_flow = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_flow = std::max(max_flow, std::max(std::abs(fvx[i]), std::abs(fvy[i])));
    }
    return (max_flow < 1e-4f) ? 1.0f : max_flow;
}

[[nodiscard]] inline bool in_view_bounds(
    float x,
    float y,
    const ClientViewState& view,
    float world_w,
    float world_h,
    Topology topo
) noexcept {
    if (!view.has_bounds) {
        return true;
    }
    if (topo == Topology::Bounded) {
        return x >= view.view_min_x && x <= view.view_max_x &&
               y >= view.view_min_y && y <= view.view_max_y;
    }
    const float span_x = view.view_max_x - view.view_min_x;
    const float span_y = view.view_max_y - view.view_min_y;
    if (span_x < 0.0f || span_y < 0.0f) {
        return false;
    }
    if (span_x < world_w) {
        const float cx = wrap_coord(0.5f * (view.view_min_x + view.view_max_x), world_w);
        if (std::abs(shortest_delta(cx, x, world_w, Topology::Toroidal)) > 0.5f * span_x) {
            return false;
        }
    }
    if (span_y < world_h) {
        const float cy = wrap_coord(0.5f * (view.view_min_y + view.view_max_y), world_h);
        if (std::abs(shortest_delta(cy, y, world_h, Topology::Toroidal)) > 0.5f * span_y) {
            return false;
        }
    }
    return true;
}

struct PackedNearTail {
    uint8_t glow4_ef4 = 0;
    uint8_t flags_grp_bit = 0;
    uint16_t group_id16 = 0;
    uint8_t ingest3_disp3_voc2 = 0;
    uint32_t rgba_packed = 0;
    uint32_t act_packed = 0;
};

[[nodiscard]] inline PackedNearTail pack_near_tail(const SnapshotEntity& se) noexcept {
    const uint8_t glow_q4 = static_cast<uint8_t>(std::clamp<int>(
        static_cast<int>(std::lround((static_cast<float>(se.glow) / 255.0f) * 15.0f)), 0, 15
    ));
    const uint8_t glow4_ef4 = static_cast<uint8_t>(
        (glow_q4 & 0x0FU) | ((se.effect_flags & 0x0FU) << 4)
    );
    const uint8_t flags_grp_bit = static_cast<uint8_t>(
        (se.flags & 0x3FU) | ((se.group_id != 0U && se.group_size >= 2U) ? 0x40U : 0U)
    );
    const uint16_t group_id16 = (se.group_id == 0U)
        ? uint16_t{0U}
        : (((se.group_id & 0xFFFFU) == 0U) ? uint16_t{1U} : static_cast<uint16_t>(se.group_id & 0xFFFFU));
    const uint8_t ingest_q3 = static_cast<uint8_t>(std::clamp<int>(
        static_cast<int>(std::lround((static_cast<float>(se.ingest_u8) / 255.0f) * 7.0f)), 0, 7
    ));
    const uint8_t display_q3 = static_cast<uint8_t>(std::clamp<int>(
        static_cast<int>(std::lround((static_cast<float>(se.display_u8) / 255.0f) * 7.0f)), 0, 7
    ));
    const uint8_t vocal_q2 = static_cast<uint8_t>(std::clamp<int>(
        static_cast<int>(std::lround((static_cast<float>(se.vocal_u8) / 255.0f) * 3.0f)), 0, 3
    ));
    const uint8_t ingest3_disp3_voc2 = static_cast<uint8_t>(
        (ingest_q3 & 0x07U) | ((display_q3 & 0x07U) << 3) | ((vocal_q2 & 0x03U) << 6)
    );
    const uint32_t rgba = static_cast<uint32_t>(se.r) |
                          (static_cast<uint32_t>(se.g) << 8) |
                          (static_cast<uint32_t>(se.b) << 16) |
                          (static_cast<uint32_t>(glow4_ef4) << 24);
    const uint32_t act = static_cast<uint32_t>(static_cast<uint8_t>(se.gait_drive_i8)) |
                         (static_cast<uint32_t>(static_cast<uint8_t>(se.turn_i8)) << 8) |
                         (static_cast<uint32_t>(static_cast<uint8_t>(se.pitch_jump_i8)) << 16) |
                         (static_cast<uint32_t>(static_cast<uint8_t>(se.limb_action_i8)) << 24);
    return PackedNearTail{glow4_ef4, flags_grp_bit, group_id16, ingest3_disp3_voc2, rgba, act};
}

} // namespace

FrameSnapshot capture_frame_snapshot(
    const Simulation& sim,
    uint32_t world_epoch,
    bool paused,
    bool turbo,
    uint8_t speed_x10,
    float measured_tps,
    bool terrain_dirty
) {
    FrameSnapshot snap{};
    snap.tick = sim.tick();
    snap.world_epoch = world_epoch;
    snap.paused = paused;
    snap.turbo = turbo;
    snap.terrain_dirty = terrain_dirty;
    snap.speed_x10 = speed_x10;
    snap.measured_tps = measured_tps;

    const WorldConfig& cfg = sim.config();
    const float sea_z = sim.fields().effective_sea_level_z();
    const float max_z_wire = std::max(sea_z, cfg.terrain_height_scale) +
                             std::max(64.0f, 0.75f * cfg.terrain_height_scale);

    const CycleState& cyc = sim.fields().cycle_state();
    snap.global_sunlight = cyc.global_sunlight;
    snap.global_temp_offset = cyc.global_temp_offset;
    snap.day_phase = cyc.day_phase;
    snap.season_phase = cyc.season_phase;
    snap.sea_level_z = sea_z;
    snap.world_width = cfg.world_width;
    snap.world_height = cfg.world_height;
    snap.max_z_wire = max_z_wire;
    snap.base_temperature = cfg.base_temperature;
    snap.enable_weather = cfg.enable_weather;
    snap.weather_mode = cfg.weather_mode;
    snap.weather_intensity = cfg.weather_intensity;
    snap.weather = sim.fields().weather_state();
    snap.topology = cfg.topology;

    const EntityPool& pool = sim.entities();
    const uint32_t n = pool.count();
    snap.slot_capacity = pool.capacity();
    snap.entities.resize(n);

    auto build_entity_meta = [&](uint32_t i) noexcept {
        const BodyBlueprint& bp = pool.blueprint[i];
        const BodyState& body = pool.body[i];
        const ActuatorState& act = pool.actuators[i];
        const uint8_t raw_flags = pool.flags[i];
        const bool suppress_motion =
            ((raw_flags & kEntityFlagDormant) != 0U) || ((raw_flags & kEntityFlagSpore) != 0U);

        SnapshotEntity se{};
        se.slot = pool.slot_at(i);
        se.id = pool.id[i];
        se.species_id = pool.species_id[i];
        se.grown_mask = body.grown_mask;
        se.com_x = body.com.x;
        se.com_y = body.com.y;
        se.com_z = body.com.z;
        se.x = pool.x[i];
        se.y = pool.y[i];
        se.z = pool.z[i];
        se.gait_phase = pool.gait_phase[i];
        se.yaw_q = quant_angle(pool.yaw[i]);
        se.pitch_q = quant_angle(pool.pitch[i]);
        se.roll_q = quant_angle(pool.roll[i]);
        se.gait_drive_i8 = suppress_motion ? int8_t{0} : quant_i8(act.gait_drive, 1.0f);
        se.turn_i8 = suppress_motion ? int8_t{0} : quant_i8(act.turn, 1.0f);
        se.pitch_jump_i8 = suppress_motion ? int8_t{0} : quant_i8(act.pitch_jump, 1.0f);
        se.limb_action_i8 = suppress_motion ? int8_t{0} : quant_i8(act.limb_action, 1.0f);
        se.r = quant_u8(pool.color_r[i], 0.0f, 1.0f);
        se.g = quant_u8(pool.color_g[i], 0.0f, 1.0f);
        se.b = quant_u8(pool.color_b[i], 0.0f, 1.0f);
        se.glow = quant_u8(act.color_glow, 0.0f, 1.0f);

        const uint8_t lt = static_cast<uint8_t>(pool.latch_type[i]) & 0x03U;
        se.flags = static_cast<uint8_t>((raw_flags & 0x0FU) | (lt << 4));
        se.hp_u8 = quant_u8(pool.hp[i] / std::max(pool.max_hp[i], 1e-4f), 0.0f, 1.0f);
        se.bp_count = bp.count;
        se.bounding_radius_x10 = static_cast<uint8_t>(
            std::clamp<int>(static_cast<int>(std::lround(body.bounding_radius * 10.0f)), 5, 255)
        );
        se.pattern_byte = pool.pattern_byte_cached[i];
        se.group_id = pool.group_id[i];
        const uint8_t sex_bits = static_cast<uint8_t>(pool.sex[i]) & 0x03U;
        const uint8_t role_bits = static_cast<uint8_t>(pool.social_role[i]) & 0x07U;
        const uint8_t alarm_bit = (pool.alarm_level[i] > 0.30f) ? 1U : 0U;
        const uint8_t spar_bit = ((pool.social_activity_flags[i] & kSocialActivitySparring) != 0U) ? 1U : 0U;
        const uint8_t feed_bit = ((pool.social_activity_flags[i] & kSocialActivityFeeding) != 0U) ? 1U : 0U;
        se.social_packed = static_cast<uint8_t>(
            sex_bits | (role_bits << 2) | (alarm_bit << 5) | (spar_bit << 6) | (feed_bit << 7)
        );
        se.dominance_u8 = quant_u8(pool.dominance_score[i], 0.0f, 18.0f);
        se.group_size = pool.group_size_cached[i];
        se.ingest_u8 = suppress_motion ? 0U : quant_u8(act.ingest, 0.0f, 1.0f);
        se.display_u8 = suppress_motion ? 0U : quant_u8(std::max(act.display, act.court * 0.85f), 0.0f, 1.0f);
        se.vocal_u8 = suppress_motion ? 0U : quant_u8(
            std::max(act.vocal, pool.vocal_cooldown[i] > 18U ? 0.85f : 0.0f), 0.0f, 1.0f
        );
        const uint8_t stunned_b = (pool.stun_ticks[i] > 0U) ? 1U : 0U;
        const uint8_t webbed_b = (pool.web_ticks[i] > 0U) ? 2U : 0U;
        const uint8_t shock_b = (pool.shock_cooldown[i] > 100U || act.shock > 0.55f) ? 4U : 0U;
        const uint8_t launch_b = (pool.launch_cooldown[i] > 60U || act.launch > 0.55f) ? 8U : 0U;
        se.effect_flags = static_cast<uint8_t>(stunned_b | webbed_b | shock_b | launch_b);

        std::array<int8_t, kMaxBodySegments> orig_to_emit{};
        orig_to_emit.fill(-1);
        uint8_t emitted = 0U;
        const uint32_t bp_count = std::min<uint32_t>(bp.count, kMaxBodySegments);
        for (uint32_t k = 0; k < bp_count; ++k) {
            if (!body.is_segment_grown(k)) {
                continue;
            }
            const SegmentGene& sg = bp.segments[k];
            if (k > 0U) {
                if (sg.parent_idx < 0 || static_cast<uint32_t>(sg.parent_idx) >= k) {
                    continue;
                }
                if (orig_to_emit[static_cast<uint32_t>(sg.parent_idx)] < 0) {
                    continue;
                }
            }
            orig_to_emit[k] = static_cast<int8_t>(emitted);
            ++emitted;
        }
        se.grown_count = emitted;
        snap.entities[i] = se;
    };

    auto build_entity_segments = [&](uint32_t i) noexcept {
        SnapshotEntity& se = snap.entities[i];
        const BodyBlueprint& bp = pool.blueprint[i];
        const BodyState& body = pool.body[i];

        uint32_t h = 2166136261U;
        h = fnv1a_32_mix(h, se.species_id);
        h = fnv1a_32_mix(h, body.grown_mask);
        h = fnv1a_32_mix(h, static_cast<uint32_t>(bp.count) |
                            (static_cast<uint32_t>(se.bounding_radius_x10) << 8) |
                            (static_cast<uint32_t>(se.pattern_byte) << 16));
        h = fnv1a_32_mix(h, static_cast<uint32_t>(std::lround(se.com_x * 64.0f)));
        h = fnv1a_32_mix(h, static_cast<uint32_t>(std::lround(se.com_y * 64.0f)));
        h = fnv1a_32_mix(h, static_cast<uint32_t>(std::lround(se.com_z * 64.0f)));

        std::array<int8_t, kMaxBodySegments> orig_to_emit{};
        orig_to_emit.fill(-1);
        uint8_t emitted = 0U;
        const uint32_t bp_count = std::min<uint32_t>(bp.count, kMaxBodySegments);
        for (uint32_t k = 0; k < bp_count; ++k) {
            if (!body.is_segment_grown(k)) {
                continue;
            }
            const SegmentGene& sg = bp.segments[k];
            int8_t compact_parent = -1;
            if (k > 0U) {
                if (sg.parent_idx < 0 || static_cast<uint32_t>(sg.parent_idx) >= k) {
                    continue;
                }
                compact_parent = orig_to_emit[static_cast<uint32_t>(sg.parent_idx)];
                if (compact_parent < 0) {
                    continue;
                }
            }

            const uint8_t hp_u8 = quant_u8(body.segment_hp[k] / std::max(segment_max_hp(sg), 1e-4f), 0.0f, 1.0f);

            SnapshotSegment ss{};
            ss.parent_idx = compact_parent;
            ss.organ_type = static_cast<uint8_t>(sg.type);
            ss.side = body.segment_side[k];
            ss.gp_channel = sg.gp_channel;
            ss.hp_u8 = hp_u8;
            ss.param = sg.param;
            ss.attach_u_u8 = quant_u8(sg.attach_u, 0.0f, 1.0f);
            ss.length_u8 = quant_u8(sg.length, 0.0f, kWireSegLenMax);
            ss.rx_u8 = quant_u8(sg.radius_x, 0.0f, kWireSegRadMax);
            ss.ry_u8 = quant_u8(sg.radius_y, 0.0f, kWireSegRadMax);
            ss.cpg_freq_u8 = quant_u8(sg.cpg_freq_mult, 0.0f, kWireCpgFreqMax);
            ss.cpg_water_scale_u8 = quant_u8(sg.cpg_water_scale, 0.0f, kWireCpgWaterScaleMax);
            ss.attach_yaw_q = quant_angle(sg.attach_yaw);
            ss.attach_pitch_q = quant_angle(sg.attach_pitch);
            ss.rest_yaw_q = quant_angle(sg.rest_yaw);
            ss.rest_pitch_q = quant_angle(sg.rest_pitch);
            ss.cpg_amp_pitch_i8 = quant_i8(sg.cpg_amp_pitch, kWireCpgAmpMax);
            ss.cpg_amp_yaw_i8 = quant_i8(sg.cpg_amp_yaw, kWireCpgAmpMax);
            ss.cpg_phase_q = quant_angle(sg.cpg_phase);

            orig_to_emit[k] = static_cast<int8_t>(emitted);
            snap.segments[se.segment_offset + emitted] = ss;
            ++emitted;

            const uint32_t w0 = static_cast<uint32_t>(static_cast<uint8_t>(ss.parent_idx)) |
                                (static_cast<uint32_t>(ss.organ_type) << 8) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(ss.side)) << 16) |
                                (static_cast<uint32_t>(ss.gp_channel) << 24);
            const uint32_t w1 = static_cast<uint32_t>(hp_u8 >> 4) |
                                (static_cast<uint32_t>(ss.param) << 8) |
                                (static_cast<uint32_t>(ss.attach_u_u8) << 16) |
                                (static_cast<uint32_t>(ss.length_u8) << 24);
            const uint32_t w2 = static_cast<uint32_t>(ss.rx_u8) |
                                (static_cast<uint32_t>(ss.ry_u8) << 8) |
                                (static_cast<uint32_t>(ss.cpg_freq_u8) << 16) |
                                (static_cast<uint32_t>(ss.cpg_water_scale_u8) << 24);
            const uint32_t w3 = static_cast<uint32_t>(static_cast<uint16_t>(ss.attach_yaw_q)) |
                                (static_cast<uint32_t>(static_cast<uint16_t>(ss.attach_pitch_q)) << 16);
            const uint32_t w4 = static_cast<uint32_t>(static_cast<uint16_t>(ss.rest_yaw_q)) |
                                (static_cast<uint32_t>(static_cast<uint16_t>(ss.rest_pitch_q)) << 16);
            const uint32_t w5 = static_cast<uint32_t>(static_cast<uint8_t>(ss.cpg_amp_pitch_i8)) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(ss.cpg_amp_yaw_i8)) << 8) |
                                (static_cast<uint32_t>(static_cast<uint16_t>(ss.cpg_phase_q)) << 16);
            h = fnv1a_32_mix(h, w0);
            h = fnv1a_32_mix(h, w1);
            h = fnv1a_32_mix(h, w2);
            h = fnv1a_32_mix(h, w3);
            h = fnv1a_32_mix(h, w4);
            h = fnv1a_32_mix(h, w5);
        }
        se.struct_hash = h;
    };

    if (n >= 1024U) {
        sim.thread_pool().parallel_for(0, n, 512U, [&](size_t beg, size_t end) {
            for (size_t iu = beg; iu < end; ++iu) {
                build_entity_meta(static_cast<uint32_t>(iu));
            }
        });
        uint32_t seg_off = 0U;
        for (uint32_t i = 0; i < n; ++i) {
            snap.entities[i].segment_offset = seg_off;
            seg_off += snap.entities[i].grown_count;
        }
        snap.segments.resize(seg_off);
        sim.thread_pool().parallel_for(0, n, 512U, [&](size_t beg, size_t end) {
            for (size_t iu = beg; iu < end; ++iu) {
                build_entity_segments(static_cast<uint32_t>(iu));
            }
        });
    } else {
        uint32_t seg_off = 0U;
        for (uint32_t i = 0; i < n; ++i) {
            build_entity_meta(i);
            snap.entities[i].segment_offset = seg_off;
            seg_off += snap.entities[i].grown_count;
        }
        snap.segments.resize(seg_off);
        for (uint32_t i = 0; i < n; ++i) {
            build_entity_segments(i);
        }
    }

    constexpr size_t kMaxLatchesPerFrame = 2048U;
    constexpr size_t kMaxSocialLinksPerFrame = 1024U;
    const uint32_t social_stride = (n > 8192U) ? ((n + 8191U) / 8192U) : 1U;

    for (uint32_t i = 0; i < n; ++i) {
        if (pool.latch_type[i] != LatchType::None && snap.latches.size() < kMaxLatchesPerFrame) {
            const BodyBlueprint& bp = pool.blueprint[i];
            const BodyState& body = pool.body[i];
            const uint8_t lcell = pool.latch_local_cell[i];
            Vec3 a_pos{pool.x[i], pool.y[i], pool.z[i]};
            if (lcell < bp.count && body.is_segment_grown(lcell)) {
                const Quat q = Quat::from_euler_yxz(pool.yaw[i], pool.pitch[i], pool.roll[i]);
                a_pos += q.rotate_vec(body.poses[lcell].local_mid());
            }
            Vec3 b_pos{pool.latch_anchor_x[i], pool.latch_anchor_y[i], pool.latch_anchor_z[i]};
            if (pool.latch_type[i] == LatchType::Host) {
                const uint32_t host_idx = pool.resolve_dense(pool.latch_target[i]);
                if (host_idx != EntityHandle::kInvalidSlot) {
                    const uint8_t hcell = pool.latch_host_cell[i];
                    b_pos = {pool.x[host_idx], pool.y[host_idx], pool.z[host_idx]};
                    if (hcell < pool.blueprint[host_idx].count && pool.body[host_idx].is_segment_grown(hcell)) {
                        const Quat hq = Quat::from_euler_yxz(
                            pool.yaw[host_idx], pool.pitch[host_idx], pool.roll[host_idx]
                        );
                        b_pos += hq.rotate_vec(pool.body[host_idx].poses[hcell].local_mid());
                    }
                }
            } else if (pool.latch_type[i] == LatchType::CarryObject) {
                const uint32_t od = sim.world_objects().resolve_dense(pool.carried_object_handle[i]);
                if (od != WorldObjectHandle::kInvalidSlot) {
                    b_pos = {
                        sim.world_objects().x[od],
                        sim.world_objects().y[od],
                        sim.world_objects().z[od]
                    };
                }
            }
            snap.latches.push_back(SnapshotLatch{
                pool.id[i], a_pos.x, a_pos.y, a_pos.z, b_pos.x, b_pos.y, b_pos.z,
                static_cast<uint8_t>(pool.latch_type[i])
            });
        }

        if (cfg.enable_social && snap.social_links.size() < kMaxSocialLinksPerFrame &&
            (social_stride == 1U || (i % social_stride) == 0U)) {
            if (pool.social_role[i] == SocialRole::Juvenile) {
                const uint32_t p = pool.resolve_dense(pool.family_parent[i]);
                if (p != EntityHandle::kInvalidSlot && p != i && p < n) {
                    const uint8_t ltype = ((pool.social_activity_flags[i] & kSocialActivityFeeding) != 0U)
                        ? static_cast<uint8_t>(SocialLinkType::ParentalFeed)
                        : static_cast<uint8_t>(SocialLinkType::FamilyBond);
                    snap.social_links.push_back(SnapshotSocialLink{
                        pool.id[i],
                        pool.x[i], pool.y[i], pool.z[i],
                        pool.x[p], pool.y[p], pool.z[p],
                        ltype
                    });
                }
            }
            if (snap.social_links.size() < kMaxSocialLinksPerFrame &&
                pool.group_id[i] != 0U && pool.group_size_cached[i] >= 2U &&
                pool.pack_coord_cached[i] >= 0.30f) {
                const uint32_t t = pool.resolve_dense(pool.pack_target[i]);
                if (t != EntityHandle::kInvalidSlot && t != i && t < n) {
                    snap.social_links.push_back(SnapshotSocialLink{
                        pool.id[i],
                        pool.x[i], pool.y[i], pool.z[i],
                        pool.x[t], pool.y[t], pool.z[t],
                        static_cast<uint8_t>(SocialLinkType::PackHunt)
                    });
                }
            }
            if (snap.social_links.size() < kMaxSocialLinksPerFrame &&
                (pool.social_activity_flags[i] & kSocialActivitySparring) != 0U) {
                const uint32_t sp = pool.resolve_dense(pool.spar_partner[i]);
                if (sp != EntityHandle::kInvalidSlot && sp < n && pool.id[i] < pool.id[sp]) {
                    snap.social_links.push_back(SnapshotSocialLink{
                        pool.id[i],
                        pool.x[i], pool.y[i], pool.z[i],
                        pool.x[sp], pool.y[sp], pool.z[sp],
                        static_cast<uint8_t>(SocialLinkType::DominanceSpar)
                    });
                }
            }
        }
    }

    // Section F: Lightweight Micro-Fauna Swarm records (8 bytes each on wire, up to 65536 captured for per-client AOI filter).
    const MicroFaunaPool& mp = sim.micro_fauna();
    const uint32_t mp_total = mp.count();
    const uint32_t m_cap = std::min<uint32_t>(mp_total, 65536U);
    if (m_cap > 0U) {
        const uint32_t m_stride = (mp_total > m_cap) ? (mp_total / m_cap) : 1U;
        snap.micro_fauna.resize(m_cap);
        auto build_micro = [&](size_t beg, size_t end) noexcept {
            for (size_t k = beg; k < end; ++k) {
                const uint32_t i = std::min(mp_total - 1U, static_cast<uint32_t>(k) * m_stride);
                const float ph_norm = (wrap_angle(mp.phase[i]) + kPi) / kTwoPi;
                const uint8_t ph6 = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(ph_norm * 63.0f)), 0, 63));
                const uint8_t gbits = static_cast<uint8_t>(mp.guild[i] & 0x03U);
                snap.micro_fauna[k] = SnapshotMicroFauna{
                    quant_u16(mp.x[i], 0.0f, cfg.world_width),
                    quant_u16(mp.y[i], 0.0f, cfg.world_height),
                    quant_u16(mp.z[i], 0.0f, max_z_wire),
                    quant_i8(wrap_angle(mp.yaw[i]), kPi),
                    static_cast<uint8_t>(gbits | (ph6 << 2))
                };
            }
        };
        if (m_cap >= 2048U) {
            sim.thread_pool().parallel_for(0, m_cap, 1024U, build_micro);
        } else {
            build_micro(0, m_cap);
        }
    }

    // Section G: Active Transient World Effects (36 bytes each on wire).
    const WorldEffectPool& we = sim.world_effects();
    const uint32_t we_cnt = we.count();
    if (we_cnt > 0U) {
        snap.world_effects.resize(we_cnt);
        for (uint32_t i = 0; i < we_cnt; ++i) {
            const float age_f = static_cast<float>(we.age_ticks[i]) /
                                static_cast<float>(std::max<uint16_t>(we.max_age_ticks[i], 1U));
            snap.world_effects[i] = SnapshotWorldEffect{
                we.kind[i],
                we.flags[i],
                quant_u8(age_f, 0.0f, 1.0f),
                quant_u8(we.color_r[i], 0.0f, 1.0f),
                quant_u8(we.color_g[i], 0.0f, 1.0f),
                quant_u8(we.color_b[i], 0.0f, 1.0f),
                we.x[i], we.y[i], we.z[i],
                we.vx[i], we.vy[i], we.vz[i],
                we.radius[i]
            };
        }
    }

    // Section H: Interactive World Objects (32 bytes each on wire: Carcasses, Eggs, FoodCaches).
    const WorldObjectPool& wo = sim.world_objects();
    const uint32_t wo_cnt = wo.count();
    if (wo_cnt > 0U) {
        snap.world_objects.resize(wo_cnt);
        for (uint32_t i = 0; i < wo_cnt; ++i) {
            const ObjectKind ok = static_cast<ObjectKind>(wo.kind[i]);
            float prog = 0.0f;
            if (ok == ObjectKind::Egg) {
                prog = std::clamp(wo.incubation_progress[i], 0.0f, 1.0f);
            } else {
                const float age_f = static_cast<float>(wo.age_ticks[i]) /
                                    static_cast<float>(std::max(1U, wo.max_age_ticks[i]));
                prog = std::clamp(1.0f - age_f, 0.0f, 1.0f);
            }
            const uint16_t bio_q = static_cast<uint16_t>(
                std::clamp<int>(static_cast<int>(std::lround(wo.biomass[i] * 100.0f)), 0, 65535)
            );
            snap.world_objects[i] = SnapshotWorldObject{
                static_cast<uint32_t>(wo.id[i] & 0xFFFFFFFFULL),
                wo.kind[i],
                static_cast<uint8_t>(wo.flags[i] & 0x07U),
                quant_u8(prog, 0.0f, 1.0f),
                quant_u8(wo.color_r[i], 0.0f, 1.0f),
                quant_u8(wo.color_g[i], 0.0f, 1.0f),
                quant_u8(wo.color_b[i], 0.0f, 1.0f),
                bio_q,
                wo.x[i], wo.y[i], wo.z[i],
                wo.radius[i],
                static_cast<float>(wo.species_id[i])
            };
        }
    }

    return snap;
}

std::vector<uint8_t> DeltaEncoderState::encode_delta(
    const FrameSnapshot& snap,
    bool force_keyframe,
    const ClientViewState& view
) {
    const bool is_keyframe = force_keyframe || needs_keyframe_ || (snap.world_epoch != last_epoch_);
    if (is_keyframe) {
        for (uint32_t s : active_slots_) {
            if (s < slots_.size()) {
                slots_[s].id = 0ULL;
            }
        }
        active_slots_.clear();
        last_epoch_ = snap.world_epoch;
        last_macro_count_ = 0U;
        has_last_view_ = false;
        needs_keyframe_ = false;
    }

    uint32_t max_slot_needed = snap.slot_capacity;
    for (const SnapshotEntity& se : snap.entities) {
        if (se.slot >= max_slot_needed) {
            max_slot_needed = se.slot + 1U;
        }
    }
    if (max_slot_needed > slots_.size()) {
        slots_.resize(max_slot_needed);
    }

    ++frame_seq_;
    const uint32_t seq = frame_seq_;

    const uint32_t total_ents = static_cast<uint32_t>(snap.entities.size());
    const float cam_x = view.has_view ? view.cam_x : (snap.world_width * 0.5f);
    const float cam_y = view.has_view ? view.cam_y : (snap.world_height * 0.5f);
    const bool macro_zoom = view.has_view && (view.px_per_unit < 0.20f);
    const bool use_aoi = view.has_view || (total_ents > kMaxNearStreamEntities);
    const float effective_aoi_r = macro_zoom
        ? 0.0f
        : (view.has_view ? std::max(64.0f, view.aoi_radius) : 3400.0f);
    const float aoi_r_sq = effective_aoi_r * effective_aoi_r;

    std::vector<uint32_t> removed_slots;
    std::vector<uint32_t> struct_indices;
    std::vector<uint32_t> kin_indices;
    std::vector<uint32_t> macro_indices;

    const size_t est_near = macro_zoom ? 1U : std::min<size_t>(total_ents, kMaxNearStreamEntities);
    struct_indices.reserve(is_keyframe ? est_near : (est_near / 16U + 8U));
    kin_indices.reserve(est_near);
    if (use_aoi) {
        macro_indices.reserve(total_ents > est_near ? (total_ents - est_near) : (total_ents / 4U));
    }

    uint32_t near_count = 0U;
    for (uint32_t idx = 0; idx < total_ents; ++idx) {
        const SnapshotEntity& se = snap.entities[idx];
        const bool is_selected = (view.selected_id != 0ULL && se.id == view.selected_id);
        bool in_near = true;
        if (!is_selected) {
            if (macro_zoom || near_count >= kMaxNearStreamEntities) {
                in_near = false;
            } else if (use_aoi) {
                const float dx = shortest_delta(cam_x, se.x, snap.world_width, snap.topology);
                const float dy = shortest_delta(cam_y, se.y, snap.world_height, snap.topology);
                if (dx * dx + dy * dy > aoi_r_sq) {
                    in_near = false;
                }
            }
        }

        if (!in_near) {
            if (in_view_bounds(se.x, se.y, view, snap.world_width, snap.world_height, snap.topology)) {
                macro_indices.push_back(idx);
            }
            continue;
        }
        ++near_count;

        const uint32_t slot = se.slot;
        ClientTrackedSlot& tr = slots_[slot];
        const PackedNearTail packed = pack_near_tail(se);

        if (tr.id == 0ULL) {
            struct_indices.push_back(idx);
            kin_indices.push_back(idx);
            tr = ClientTrackedSlot{
                se.id, se.struct_hash, se.x, se.y, se.z, se.gait_phase,
                se.yaw_q, se.pitch_q, se.roll_q,
                packed.act_packed, packed.rgba_packed,
                packed.flags_grp_bit, se.hp_u8,
                packed.group_id16, se.social_packed, packed.ingest3_disp3_voc2,
                seq
            };
            active_slots_.push_back(slot);
        } else if (tr.id != se.id) {
            // Slot reused by a newly spawned entity since last client frame: remove old occupant first, then define new.
            if (!is_keyframe) {
                removed_slots.push_back(slot);
            }
            struct_indices.push_back(idx);
            kin_indices.push_back(idx);
            tr = ClientTrackedSlot{
                se.id, se.struct_hash, se.x, se.y, se.z, se.gait_phase,
                se.yaw_q, se.pitch_q, se.roll_q,
                packed.act_packed, packed.rgba_packed,
                packed.flags_grp_bit, se.hp_u8,
                packed.group_id16, se.social_packed, packed.ingest3_disp3_voc2,
                seq
            };
        } else {
            tr.last_seen_seq = seq;
            if (tr.struct_hash != se.struct_hash) {
                struct_indices.push_back(idx);
                tr.struct_hash = se.struct_hash;
            }
            const bool kin_changed =
                is_keyframe ||
                std::abs(tr.x - se.x) > 0.02f ||
                std::abs(tr.y - se.y) > 0.02f ||
                std::abs(tr.z - se.z) > 0.02f ||
                std::abs(tr.gait_phase - se.gait_phase) > 0.015f ||
                std::abs(static_cast<int>(tr.yaw_q) - static_cast<int>(se.yaw_q)) > 12 ||
                std::abs(static_cast<int>(tr.pitch_q) - static_cast<int>(se.pitch_q)) > 12 ||
                std::abs(static_cast<int>(tr.roll_q) - static_cast<int>(se.roll_q)) > 12 ||
                tr.act_packed != packed.act_packed ||
                tr.rgba_packed != packed.rgba_packed ||
                tr.flags_grp_bit != packed.flags_grp_bit ||
                tr.hp_u8 != se.hp_u8 ||
                tr.group_id16 != packed.group_id16 ||
                tr.social_packed != se.social_packed ||
                tr.ingest3_disp3_voc2 != packed.ingest3_disp3_voc2;
            if (kin_changed) {
                kin_indices.push_back(idx);
                tr.x = se.x;
                tr.y = se.y;
                tr.z = se.z;
                tr.gait_phase = se.gait_phase;
                tr.yaw_q = se.yaw_q;
                tr.pitch_q = se.pitch_q;
                tr.roll_q = se.roll_q;
                tr.act_packed = packed.act_packed;
                tr.rgba_packed = packed.rgba_packed;
                tr.flags_grp_bit = packed.flags_grp_bit;
                tr.hp_u8 = se.hp_u8;
                tr.group_id16 = packed.group_id16;
                tr.social_packed = se.social_packed;
                tr.ingest3_disp3_voc2 = packed.ingest3_disp3_voc2;
            }
        }
    }

    if (!is_keyframe) {
        size_t i = 0;
        while (i < active_slots_.size()) {
            const uint32_t s = active_slots_[i];
            if (slots_[s].last_seen_seq != seq) {
                removed_slots.push_back(s);
                slots_[s].id = 0ULL;
                active_slots_[i] = active_slots_.back();
                active_slots_.pop_back();
            } else {
                ++i;
            }
        }
    }

    const bool view_changed_for_macro =
        !has_last_view_ ||
        last_view_.has_view != view.has_view ||
        last_view_.has_bounds != view.has_bounds ||
        last_view_.selected_id != view.selected_id ||
        std::abs(last_view_.cam_x - view.cam_x) > 0.25f ||
        std::abs(last_view_.cam_y - view.cam_y) > 0.25f ||
        std::abs(last_view_.aoi_radius - view.aoi_radius) > 0.5f ||
        std::abs(last_view_.px_per_unit - view.px_per_unit) > 1e-4f ||
        (view.has_bounds && (
            std::abs(last_view_.view_min_x - view.view_min_x) > 0.5f ||
            std::abs(last_view_.view_min_y - view.view_min_y) > 0.5f ||
            std::abs(last_view_.view_max_x - view.view_max_x) > 0.5f ||
            std::abs(last_view_.view_max_y - view.view_max_y) > 0.5f));
    has_last_view_ = true;
    last_view_ = view;

    const uint32_t cur_macro_cnt = static_cast<uint32_t>(macro_indices.size());
    const bool emit_macro =
        is_keyframe ||
        (cur_macro_cnt == 0U && last_macro_count_ > 0U) ||
        (cur_macro_cnt > 0U && (
            last_macro_count_ == 0U ||
            ((seq & 1U) == 1U) ||
            view_changed_for_macro
        ));
    if (emit_macro) {
        last_macro_count_ = cur_macro_cnt;
    }
    const uint32_t wire_macro_cnt = emit_macro ? cur_macro_cnt : 0U;

    // Filter micro-fauna: apply viewport-AABB culling when view.has_bounds is set,
    // otherwise prioritize inside camera AOI + decimated continental sample up to kMaxStreamMicroFauna.
    std::vector<uint32_t> micro_sel;
    bool use_micro_sel = false;
    const uint32_t mf_total = static_cast<uint32_t>(snap.micro_fauna.size());
    if (mf_total > 0U && view.has_bounds) {
        use_micro_sel = true;
        std::vector<uint32_t> micro_in_view;
        micro_in_view.reserve(std::min<uint32_t>(mf_total, kMaxStreamMicroFauna));
        const float inv_u16 = 1.0f / 65535.0f;
        for (uint32_t m = 0; m < mf_total; ++m) {
            const SnapshotMicroFauna& mf = snap.micro_fauna[m];
            const float mx = static_cast<float>(mf.x_q) * inv_u16 * snap.world_width;
            const float my = static_cast<float>(mf.y_q) * inv_u16 * snap.world_height;
            if (in_view_bounds(mx, my, view, snap.world_width, snap.world_height, snap.topology)) {
                micro_in_view.push_back(m);
            }
        }
        if (micro_in_view.size() <= kMaxStreamMicroFauna) {
            micro_sel = std::move(micro_in_view);
        } else {
            micro_sel.resize(kMaxStreamMicroFauna);
            const size_t avail = micro_in_view.size();
            for (uint32_t k = 0; k < kMaxStreamMicroFauna; ++k) {
                const size_t idx_in_view = (static_cast<size_t>(k) * avail) / kMaxStreamMicroFauna;
                micro_sel[k] = micro_in_view[idx_in_view];
            }
        }
    } else if (mf_total > 0U && (use_aoi && mf_total > kMaxStreamMicroFauna)) {
        use_micro_sel = true;
        micro_sel.reserve(kMaxStreamMicroFauna);
        const uint16_t cam_xq = quant_u16(cam_x, 0.0f, snap.world_width);
        const uint16_t cam_yq = quant_u16(cam_y, 0.0f, snap.world_height);
        const float mf_aoi_r = std::max(64.0f, effective_aoi_r);
        const int rad_xq = static_cast<int>(std::min(65535.0f, (mf_aoi_r / std::max(snap.world_width, 1.0f)) * 65535.0f));
        const int rad_yq = static_cast<int>(std::min(65535.0f, (mf_aoi_r / std::max(snap.world_height, 1.0f)) * 65535.0f));
        const uint32_t near_budget = (kMaxStreamMicroFauna * 3U) / 4U;
        for (uint32_t m = 0; m < mf_total && micro_sel.size() < near_budget; ++m) {
            int dxq = std::abs(static_cast<int>(snap.micro_fauna[m].x_q) - static_cast<int>(cam_xq));
            int dyq = std::abs(static_cast<int>(snap.micro_fauna[m].y_q) - static_cast<int>(cam_yq));
            if (snap.topology == Topology::Toroidal) {
                dxq = std::min(dxq, 65535 - dxq);
                dyq = std::min(dyq, 65535 - dyq);
            }
            if (dxq <= rad_xq && dyq <= rad_yq) {
                micro_sel.push_back(m);
            }
        }
        const uint32_t rem_budget = kMaxStreamMicroFauna - static_cast<uint32_t>(micro_sel.size());
        if (rem_budget > 0U) {
            const uint32_t stride = std::max(1U, mf_total / rem_budget);
            for (uint32_t m = 0; m < mf_total && micro_sel.size() < kMaxStreamMicroFauna; m += stride) {
                micro_sel.push_back(m);
            }
        }
    }
    const uint32_t wire_micro_cnt = use_micro_sel
        ? static_cast<uint32_t>(micro_sel.size())
        : std::min<uint32_t>(mf_total, kMaxStreamMicroFauna);

    size_t struct_bytes = 0;
    for (uint32_t idx : struct_indices) {
        struct_bytes += kWireStructEntHdrBytes + static_cast<size_t>(snap.entities[idx].grown_count) * kWireSegBytes;
    }
    const size_t total_size =
        kWireFrameDeltaHdrBytes +
        4U + removed_slots.size() * 4U +
        4U + struct_bytes +
        4U + kin_indices.size() * kWireNearKinBytes +
        4U + static_cast<size_t>(wire_macro_cnt) * kWireMacroBytes +
        4U + snap.latches.size() * kWireLatchBytes +
        4U + snap.social_links.size() * kWireSocialLinkBytes +
        4U + static_cast<size_t>(wire_micro_cnt) * kWireMicroFaunaBytes +
        4U + snap.world_effects.size() * kWireWorldEffectBytes +
        4U + snap.world_objects.size() * kWireWorldObjectBytes;

    ByteWriter w(total_size);

    // 4-byte common header
    w.u8(static_cast<uint8_t>(WireMsgType::FrameDelta));
    w.u8(kWireProtocolVersion);
    const uint8_t sim_flags =
        (snap.paused ? kFrameFlagPaused : 0U) |
        (snap.turbo ? kFrameFlagTurbo : 0U) |
        (is_keyframe ? kFrameFlagKeyframe : 0U) |
        (snap.terrain_dirty ? kFrameFlagTerrainDirty : 0U) |
        (emit_macro ? kFrameFlagHasMacro : 0U);
    w.u8(sim_flags);
    w.u8(snap.speed_x10);

    // Frame metadata (44 bytes: [4..47])
    w.u64(snap.tick);
    w.u32(seq);
    w.u32(snap.world_epoch);
    w.f32(snap.measured_tps);
    w.f32(snap.global_sunlight);
    w.f32(snap.global_temp_offset);
    w.f32(snap.day_phase);
    w.f32(snap.season_phase);
    w.u32(total_ents);
    w.f32(snap.sea_level_z);

    // Live camera-local weather & primary synoptic front metadata (28 bytes: [48..75])
    const float w_sample_x = view.has_view ? cam_x : (0.5f * snap.world_width);
    const float w_sample_y = view.has_view ? cam_y : (0.5f * snap.world_height);
    const LocalWeatherSample lw = FieldGrid::evaluate_weather_at(
        snap.weather,
        w_sample_x,
        w_sample_y,
        snap.world_width,
        snap.world_height,
        snap.topology,
        snap.weather_intensity,
        snap.enable_weather,
        snap.weather_mode,
        snap.base_temperature + snap.global_temp_offset,
        false
    );
    const uint8_t weather_mode_flags = static_cast<uint8_t>(
        (static_cast<uint8_t>(snap.weather_mode) & 0x7FU) | (snap.enable_weather ? 0x80U : 0U)
    );
    // Pick strongest active synoptic front for cloud-shadow / radar footprint rendering.
    uint8_t primary_front_kind = 255U;
    float primary_fx = 0.5f * snap.world_width;
    float primary_fy = 0.5f * snap.world_height;
    float primary_frad = 0.0f;
    float best_front_peak = -1.0f;
    if (snap.enable_weather) {
        for (const WeatherFront& wf : snap.weather.fronts) {
            if (wf.active != 0U && wf.peak_intensity > best_front_peak) {
                best_front_peak = wf.peak_intensity;
                primary_front_kind = static_cast<uint8_t>(wf.kind);
                primary_fx = apply_topology_coord(wf.cx, snap.world_width, snap.topology);
                primary_fy = apply_topology_coord(wf.cy, snap.world_height, snap.topology);
                primary_frad = 0.5f * (wf.rx + wf.ry);
            }
        }
    }
    const float max_world_dim = std::max(snap.world_width, snap.world_height);
    w.u8(static_cast<uint8_t>(lw.kind));                                 // [48]
    w.u8(weather_mode_flags);                                            // [49]
    w.u8(quant_u8(lw.cloud_cover, 0.0f, 1.0f));                          // [50]
    w.u8(quant_u8(snap.weather.lightning_flash, 0.0f, 1.0f));            // [51]
    w.f32(lw.wind.x);                                                    // [52..55]
    w.f32(lw.wind.y);                                                    // [56..59]
    w.f32(lw.precip);                                                    // [60..63]
    w.f32(lw.fog);                                                       // [64..67]
    w.u8(quant_u8(lw.snow_frac, 0.0f, 1.0f));                            // [68]
    w.u8(primary_front_kind);                                            // [69]
    w.u16(quant_u16(primary_fx, 0.0f, snap.world_width));                // [70..71]
    w.u16(quant_u16(primary_fy, 0.0f, snap.world_height));               // [72..73]
    w.u16(quant_u16(primary_frad, 0.0f, max_world_dim));                 // [74..75]

    // Section A: Removed Near-AOI Slots (4 bytes each)
    w.u32(static_cast<uint32_t>(removed_slots.size()));
    for (uint32_t rslot : removed_slots) {
        w.u32(rslot);
    }

    // Section B: Added / Structurally Changed Near-AOI Entities (32 bytes + 24 bytes/segment)
    w.u32(static_cast<uint32_t>(struct_indices.size()));
    for (uint32_t idx : struct_indices) {
        const SnapshotEntity& se = snap.entities[idx];
        w.u32(se.slot);
        w.u64(se.id);
        w.u32(se.species_id);
        w.f32(se.com_x);
        w.f32(se.com_y);
        w.f32(se.com_z);
        w.u8(se.grown_count);
        w.u8(se.bounding_radius_x10);
        w.u8(se.pattern_byte);
        w.u8(0U); // reserved / alignment
        for (uint32_t s = 0; s < se.grown_count; ++s) {
            const SnapshotSegment& ss = snap.segments[se.segment_offset + s];
            w.i8(ss.parent_idx);
            w.u8(ss.organ_type);
            w.i8(ss.side);
            w.u8(ss.gp_channel);
            w.u8(ss.hp_u8);
            w.u8(ss.param);
            w.u8(ss.attach_u_u8);
            w.u8(ss.length_u8);
            w.u8(ss.rx_u8);
            w.u8(ss.ry_u8);
            w.u8(ss.cpg_freq_u8);
            w.u8(ss.cpg_water_scale_u8);
            w.i16(ss.attach_yaw_q);
            w.i16(ss.attach_pitch_q);
            w.i16(ss.rest_yaw_q);
            w.i16(ss.rest_pitch_q);
            w.i8(ss.cpg_amp_pitch_i8);
            w.i8(ss.cpg_amp_yaw_i8);
            w.i16(ss.cpg_phase_q);
        }
    }

    // Section C_Near: Slot-Addressed 3D Kinematic, Visual & Social Updates (40 bytes each)
    w.u32(static_cast<uint32_t>(kin_indices.size()));
    for (uint32_t idx : kin_indices) {
        const SnapshotEntity& se = snap.entities[idx];
        const PackedNearTail packed = pack_near_tail(se);
        w.u32(se.slot);
        w.f32(se.x);
        w.f32(se.y);
        w.f32(se.z);
        w.f32(se.gait_phase);
        w.i16(se.yaw_q);
        w.i16(se.pitch_q);
        w.i16(se.roll_q);
        w.i8(se.gait_drive_i8);
        w.i8(se.turn_i8);
        w.i8(se.pitch_jump_i8);
        w.i8(se.limb_action_i8);
        w.u8(se.r);
        w.u8(se.g);
        w.u8(se.b);
        w.u8(packed.glow4_ef4);
        w.u8(packed.flags_grp_bit);
        w.u8(se.hp_u8);
        w.u16(packed.group_id16);
        w.u8(se.social_packed);
        w.u8(packed.ingest3_disp3_voc2);
    }

    // Section C_Macro: Continental Macro-Impostor Tier (8 bytes each)
    w.u32(wire_macro_cnt);
    if (emit_macro) {
        const float max_z_denom = std::max(snap.max_z_wire, 1e-4f);
        for (uint32_t idx : macro_indices) {
            const SnapshotEntity& se = snap.entities[idx];
            w.u16(quant_u16(se.x, 0.0f, snap.world_width));
            w.u16(quant_u16(se.y, 0.0f, snap.world_height));

            const float z_norm = std::isfinite(se.z) ? (se.z / max_z_denom) : 0.0f;
            const uint16_t z_q11 = static_cast<uint16_t>(std::clamp<int>(
                static_cast<int>(std::lround(z_norm * 2047.0f)), 0, 2047
            ));
            const float yaw = (static_cast<float>(se.yaw_q) / 32767.0f) * kPi;
            const float yaw_norm = (wrap_angle(yaw) + kPi) / kTwoPi;
            const uint16_t yaw_q5 = static_cast<uint16_t>(std::clamp<int>(
                static_cast<int>(std::lround(yaw_norm * 31.0f)), 0, 31
            ));
            const uint16_t z11_yaw5 = static_cast<uint16_t>((z_q11 & 0x07FFU) | ((yaw_q5 & 0x1FU) << 11));
            w.u16(z11_yaw5);

            const uint16_t rad3 = static_cast<uint16_t>(std::clamp<int>(
                static_cast<int>(std::lround(((static_cast<float>(se.bounding_radius_x10) * 0.1f) - 1.5f) * 0.5f)),
                0, 7
            ));
            const uint16_t dorm_bit = ((se.flags & kEntityFlagDormant) != 0U) ? 1U : 0U;
            const uint16_t rgb444_rad3_flag1 = static_cast<uint16_t>(
                ((static_cast<uint16_t>(se.r) >> 4) & 0x0FU) |
                (((static_cast<uint16_t>(se.g) >> 4) & 0x0FU) << 4) |
                (((static_cast<uint16_t>(se.b) >> 4) & 0x0FU) << 8) |
                ((rad3 & 0x07U) << 12) |
                (dorm_bit << 15)
            );
            w.u16(rgb444_rad3_flag1);
        }
    }

    // Section D: Active 3D Latch Tethers (33 bytes each)
    w.u32(static_cast<uint32_t>(snap.latches.size()));
    for (const SnapshotLatch& l : snap.latches) {
        w.u64(l.id);
        w.f32(l.ax);
        w.f32(l.ay);
        w.f32(l.az);
        w.f32(l.bx);
        w.f32(l.by);
        w.f32(l.bz);
        w.u8(l.latch_type);
    }

    // Section E: Active 3D Social Links (33 bytes each)
    w.u32(static_cast<uint32_t>(snap.social_links.size()));
    for (const SnapshotSocialLink& sl : snap.social_links) {
        w.u64(sl.src_id);
        w.f32(sl.ax);
        w.f32(sl.ay);
        w.f32(sl.az);
        w.f32(sl.bx);
        w.f32(sl.by);
        w.f32(sl.bz);
        w.u8(sl.link_type);
    }

    // Section F: Lightweight Micro-Fauna Swarms (8 bytes each)
    w.u32(wire_micro_cnt);
    if (use_micro_sel) {
        for (uint32_t m_idx : micro_sel) {
            const SnapshotMicroFauna& mf = snap.micro_fauna[m_idx];
            w.u16(mf.x_q);
            w.u16(mf.y_q);
            w.u16(mf.z_q);
            w.i8(mf.yaw_i8);
            w.u8(mf.guild_phase);
        }
    } else {
        for (uint32_t m = 0; m < wire_micro_cnt; ++m) {
            const SnapshotMicroFauna& mf = snap.micro_fauna[m];
            w.u16(mf.x_q);
            w.u16(mf.y_q);
            w.u16(mf.z_q);
            w.i8(mf.yaw_i8);
            w.u8(mf.guild_phase);
        }
    }

    // Section G: Active Transient World Effects (36 bytes each)
    w.u32(static_cast<uint32_t>(snap.world_effects.size()));
    for (const SnapshotWorldEffect& ef : snap.world_effects) {
        w.u8(ef.kind);
        w.u8(ef.flags);
        w.u8(ef.age_frac_u8);
        w.u8(ef.r);
        w.u8(ef.g);
        w.u8(ef.b);
        w.u16(0U);
        w.f32(ef.x);
        w.f32(ef.y);
        w.f32(ef.z);
        w.f32(ef.bx);
        w.f32(ef.by);
        w.f32(ef.bz);
        w.f32(ef.radius);
    }

    // Section H: Interactive World Objects (32 bytes each)
    w.u32(static_cast<uint32_t>(snap.world_objects.size()));
    for (const SnapshotWorldObject& wo : snap.world_objects) {
        w.u32(wo.id);
        w.u8(wo.kind);
        w.u8(wo.flags);
        w.u8(wo.progress_u8);
        w.u8(wo.r);
        w.u8(wo.g);
        w.u8(wo.b);
        w.u16(wo.biomass_x100);
        w.f32(wo.x);
        w.f32(wo.y);
        w.f32(wo.z);
        w.f32(wo.radius);
        w.f32(wo.aux);
    }

    return std::move(w.buf);
}

std::vector<uint8_t> encode_world_init(const Simulation& sim, uint32_t world_epoch) {
    const WorldConfig& cfg = sim.config();
    const FieldGrid& fg = sim.fields();
    const uint32_t gw = fg.width();
    const uint32_t gh = fg.height();
    const size_t n = static_cast<size_t>(gw) * static_cast<size_t>(gh);
    const float max_flow = compute_max_flow(fg);
    const float elev_max = std::max(cfg.terrain_height_scale, 1e-4f);

    // 104-byte header + 7 * n bytes terrain payload (u16 height + u8 biome + u8 moisture + u8 river_flux + i8 flow_vx + i8 flow_vy).
    ByteWriter w(104U + n * 7U);

    // 4-byte common header
    w.u8(static_cast<uint8_t>(WireMsgType::WorldInit));
    w.u8(kWireProtocolVersion);
    w.u8(static_cast<uint8_t>(cfg.topology));
    const uint8_t cfg_flags =
        (cfg.enable_ecology ? 1U : 0U) |
        (cfg.enable_reproduction ? 2U : 0U) |
        (cfg.enable_social ? 4U : 0U);
    w.u8(cfg_flags);

    w.u32(world_epoch);                              // [4..7]
    w.u64(cfg.seed);                                 // [8..15]
    w.f32(cfg.world_width);                          // [16..19]
    w.f32(cfg.world_height);                         // [20..23]
    w.u32(gw);                                       // [24..27]
    w.u32(gh);                                       // [28..31]
    w.f32(cfg.sea_level);                            // [32..35]
    w.f32(cfg.terrain_height_scale);                 // [36..39]
    w.u8(static_cast<uint8_t>(cfg.map_preset));      // [40]
    w.u8(static_cast<uint8_t>(cfg.start_origin));    // [41]
    w.u8(static_cast<uint8_t>(cfg.biome_target));    // [42]
    w.u8(static_cast<uint8_t>((static_cast<uint8_t>(cfg.weather_mode) & 0x7FU) | (cfg.enable_weather ? 0x80U : 0U))); // [43]
    w.f32(cfg.eye_vision_range);                     // [44..47]
    w.f32(cfg.eye_half_fov);                         // [48..51]
    w.f32(cfg.base_temperature);                     // [52..55]
    w.f32(cfg.temp_season_amp);                      // [56..59]
    w.f32(cfg.temp_day_amp);                         // [60..63]
    w.f32(cfg.plant_growth_rate);                    // [64..67]
    w.f32(cfg.plant_carrying_capacity);              // [68..71]
    w.f32(cfg.current_strength);                     // [72..75]
    w.f32(cfg.mutation_rate_scale);                  // [76..79]
    w.u32(cfg.abiogenesis_floor);                    // [80..83]
    w.u32(cfg.max_entities);                         // [84..87]
    w.u32(static_cast<uint32_t>(cfg.day_length_ticks));    // [88..91]
    w.u32(static_cast<uint32_t>(cfg.season_length_ticks)); // [92..95]
    w.f32(max_flow);                                 // [96..99]
    w.f32(cfg.weather_intensity);                    // [100..103]

    write_terrain_layers(w, fg, elev_max, max_flow);
    return std::move(w.buf);
}

std::vector<uint8_t> encode_field_snapshot(const Simulation& sim, uint8_t layer_mask) {
    const FieldGrid& fg = sim.fields();
    const WorldConfig& cfg = sim.config();
    const uint32_t gw = fg.width();
    const uint32_t gh = fg.height();
    const size_t full_n = static_cast<size_t>(gw) * static_cast<size_t>(gh);

    uint32_t stride = 1U;
    while (((gw + stride - 1U) / stride) > kMaxFieldOverlayDim ||
           ((gh + stride - 1U) / stride) > kMaxFieldOverlayDim) {
        stride *= 2U;
    }
    const uint32_t ov_w = std::max(1U, (gw + stride - 1U) / stride);
    const uint32_t ov_h = std::max(1U, (gh + stride - 1U) / stride);
    const size_t ov_n = static_cast<size_t>(ov_w) * static_cast<size_t>(ov_h);

    size_t total = 20U;
    for (uint32_t bit = 0; bit < 7; ++bit) {
        if ((layer_mask & (1U << bit)) != 0U) {
            total += ov_n;
        }
    }
    if ((layer_mask & kFieldLayerTerrain) != 0U) {
        total += 4U + 7U * full_n;
    }

    ByteWriter w(total);
    w.u8(static_cast<uint8_t>(WireMsgType::FieldSnapshot));
    w.u8(kWireProtocolVersion);
    w.u8(layer_mask);
    w.u8(static_cast<uint8_t>(std::min<uint32_t>(stride, 255U)));
    w.u32(ov_w);
    w.u32(ov_h);
    w.u64(sim.tick());

    auto write_overlay_layer = [&](const std::vector<float>& arr, float lo, float hi) noexcept {
        if (stride == 1U) {
            for (size_t i = 0; i < full_n; ++i) {
                w.u8(quant_u8(arr[i], lo, hi));
            }
            return;
        }
        for (uint32_t oy = 0; oy < ov_h; ++oy) {
            const uint32_t y0 = oy * stride;
            const uint32_t y1 = std::min(gh, y0 + stride);
            for (uint32_t ox = 0; ox < ov_w; ++ox) {
                const uint32_t x0 = ox * stride;
                const uint32_t x1 = std::min(gw, x0 + stride);
                float sum = 0.0f;
                uint32_t cnt = 0U;
                for (uint32_t y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(y) * gw;
                    for (uint32_t x = x0; x < x1; ++x) {
                        sum += arr[row + x];
                        ++cnt;
                    }
                }
                const float avg = (cnt > 0U) ? (sum / static_cast<float>(cnt)) : lo;
                w.u8(quant_u8(avg, lo, hi));
            }
        }
    };

    const float area_scale = fg.cell_area_scale();
    if ((layer_mask & kFieldLayerPlant) != 0U) {
        const float cap = std::max(0.25f, cfg.plant_carrying_capacity * area_scale);
        write_overlay_layer(fg.plant_biomass(), 0.0f, cap);
    }
    if ((layer_mask & kFieldLayerNutrient) != 0U) {
        write_overlay_layer(fg.dissolved_nutrient(), 0.0f, 3.0f * area_scale);
    }
    if ((layer_mask & kFieldLayerDetritus) != 0U) {
        write_overlay_layer(fg.detritus(), 0.0f, 2.5f * area_scale);
    }
    if ((layer_mask & kFieldLayerTemperature) != 0U) {
        write_overlay_layer(fg.temperature(), -15.0f, 55.0f);
    }
    for (uint32_t ch = 0; ch < 3; ++ch) {
        if ((layer_mask & (kFieldLayerPhero0 << ch)) != 0U) {
            write_overlay_layer(fg.pheromone(ch), 0.0f, 1.5f);
        }
    }
    if ((layer_mask & kFieldLayerTerrain) != 0U) {
        const float max_flow = compute_max_flow(fg);
        const float elev_max = std::max(cfg.terrain_height_scale, 1e-4f);
        w.f32(max_flow);
        write_terrain_layers(w, fg, elev_max, max_flow);
    }

    return std::move(w.buf);
}

std::vector<uint8_t> encode_terrain_patch(const Simulation& sim, const TerrainDirtyRect& rect) {
    const FieldGrid& fg = sim.fields();
    const WorldConfig& cfg = sim.config();
    const uint32_t gw = fg.width();
    const uint32_t gh = fg.height();
    if (!rect.valid || gw == 0U || gh == 0U) {
        return {};
    }

    const uint32_t x0 = std::min(rect.x0, gw - 1U);
    const uint32_t y0 = std::min(rect.y0, gh - 1U);
    const uint32_t x1 = std::min(std::max(x0, rect.x1), gw - 1U);
    const uint32_t y1 = std::min(std::max(y0, rect.y1), gh - 1U);
    const uint32_t rw = x1 - x0 + 1U;
    const uint32_t rh = y1 - y0 + 1U;
    const size_t patch_n = static_cast<size_t>(rw) * static_cast<size_t>(rh);

    const float max_flow = std::max(cfg.current_strength * 1.5f, 1.0f);
    const float elev_max = std::max(cfg.terrain_height_scale, 1e-4f);

    ByteWriter w(24U + patch_n * 7U);
    w.u8(static_cast<uint8_t>(WireMsgType::TerrainPatch));
    w.u8(kWireProtocolVersion);
    w.u16(0U);
    w.u32(gw);
    w.u32(gh);
    w.u16(static_cast<uint16_t>(x0));
    w.u16(static_cast<uint16_t>(y0));
    w.u16(static_cast<uint16_t>(rw));
    w.u16(static_cast<uint16_t>(rh));
    w.f32(max_flow);

    const auto& elev = fg.elevation();
    const auto& biomes = fg.biome();
    const auto& moist = fg.moisture();
    const auto& rflux = fg.river_flux();
    const auto& fvx = fg.flow_vx();
    const auto& fvy = fg.flow_vy();

    for (uint32_t y = y0; y <= y1; ++y) {
        const size_t row = static_cast<size_t>(y) * gw;
        for (uint32_t x = x0; x <= x1; ++x) {
            w.u16(quant_u16(elev[row + x], 0.0f, elev_max));
        }
    }
    for (uint32_t y = y0; y <= y1; ++y) {
        w.bytes(biomes.data() + static_cast<size_t>(y) * gw + x0, rw);
    }
    for (uint32_t y = y0; y <= y1; ++y) {
        const size_t row = static_cast<size_t>(y) * gw;
        for (uint32_t x = x0; x <= x1; ++x) {
            w.u8(quant_u8(moist[row + x], 0.0f, 1.0f));
        }
    }
    for (uint32_t y = y0; y <= y1; ++y) {
        const size_t row = static_cast<size_t>(y) * gw;
        for (uint32_t x = x0; x <= x1; ++x) {
            w.u8(quant_u8(rflux[row + x], 0.0f, 1.0f));
        }
    }
    for (uint32_t y = y0; y <= y1; ++y) {
        const size_t row = static_cast<size_t>(y) * gw;
        for (uint32_t x = x0; x <= x1; ++x) {
            w.i8(quant_i8(fvx[row + x], max_flow));
        }
    }
    for (uint32_t y = y0; y <= y1; ++y) {
        const size_t row = static_cast<size_t>(y) * gw;
        for (uint32_t x = x0; x <= x1; ++x) {
            w.i8(quant_i8(fvy[row + x], max_flow));
        }
    }

    return std::move(w.buf);
}

std::string encode_inspector_json(const Simulation& sim, uint64_t entity_id) {
    const uint32_t idx = sim.find_dense_by_id(entity_id);
    if (idx == EntityHandle::kInvalidSlot) {
        return std::string("{\"type\":\"inspector\",\"found\":false,\"id\":") +
               std::to_string(entity_id) + "}";
    }

    const EntityPool& pool = sim.entities();
    const BodyBlueprint& bp = pool.blueprint[idx];
    const BodyState& body = pool.body[idx];
    const PhysiologyTraits& tr = pool.traits[idx];
    const BrainGenome& brain = pool.brain[idx];
    const BrainRuntimeState& bstate = pool.brain_state[idx];
    const MultiVisionReading& mvis = pool.vision[idx];
    const VisionReading& vis = mvis.primary;

    BrainDebugState dbg{};
    (void)sim.evaluate_entity_brain_debug(idx, dbg);

    const float water_depth = sim.fields().sample_effective_water_depth(pool.x[idx], pool.y[idx]);
    const float shelter_cov = sim.fields().sample_shelter(pool.x[idx], pool.y[idx]);
    const float terr_z_ins = sim.fields().sample_height(pool.x[idx], pool.y[idx]);
    uint64_t carried_obj_id = 0ULL;
    if (pool.latch_type[idx] == LatchType::CarryObject) {
        const uint32_t od = sim.world_objects().resolve_dense(pool.carried_object_handle[idx]);
        if (od != WorldObjectHandle::kInvalidSlot) {
            carried_obj_id = sim.world_objects().id[od];
        }
    }
    const float altitude = std::max(0.0f, pool.z[idx] - std::max(terr_z_ins, sim.fields().effective_sea_level_z()));
    const float wing_area = body.total_wing_area;
    const float wing_loading = (wing_area > 0.1f) ? (pool.mass[idx] / wing_area) : 0.0f;
    const BiomeType biome = sim.fields().sample_biome(pool.x[idx], pool.y[idx]);

    uint64_t alpha_id = 0ULL;
    const uint32_t alpha_d = pool.resolve_dense(pool.group_alpha[idx]);
    if (alpha_d != EntityHandle::kInvalidSlot && alpha_d < pool.count()) {
        alpha_id = pool.id[alpha_d];
    }
    uint64_t fam_parent_id = 0ULL;
    const uint32_t fpar_d = pool.resolve_dense(pool.family_parent[idx]);
    if (fpar_d != EntityHandle::kInvalidSlot && fpar_d < pool.count()) {
        fam_parent_id = pool.id[fpar_d];
    }
    uint64_t pack_tgt_id = 0ULL;
    const uint32_t ptgt_d = pool.resolve_dense(pool.pack_target[idx]);
    if (ptgt_d != EntityHandle::kInvalidSlot && ptgt_d < pool.count()) {
        pack_tgt_id = pool.id[ptgt_d];
    }
    uint32_t offspring_count = 0U;
    const EntityHandle self_h = pool.handle_at(idx);
    for (uint32_t k = 0; k < pool.count(); ++k) {
        if (k != idx && pool.family_parent[k] == self_h) {
            ++offspring_count;
        }
    }

    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "{\"type\":\"inspector\",\"found\":true,\"tick\":" << sim.tick()
       << ",\"id\":" << pool.id[idx]
       << ",\"parent_id\":" << pool.parent_id[idx]
       << ",\"species_id\":" << pool.species_id[idx]
       << ",\"generation\":" << pool.generation[idx]
       << ",\"age_ticks\":" << pool.age_ticks[idx]
       << ",\"x\":" << safe_num(pool.x[idx])
       << ",\"y\":" << safe_num(pool.y[idx])
       << ",\"z\":" << safe_num(pool.z[idx])
       << ",\"angle\":" << safe_num(pool.yaw[idx])
       << ",\"pitch\":" << safe_num(pool.pitch[idx])
       << ",\"roll\":" << safe_num(pool.roll[idx])
       << ",\"vx\":" << safe_num(pool.vx[idx])
       << ",\"vy\":" << safe_num(pool.vy[idx])
       << ",\"vz\":" << safe_num(pool.vz[idx])
       << ",\"omega\":" << safe_num(pool.omega_yaw[idx])
       << ",\"gait_phase\":" << safe_num(pool.gait_phase[idx])
       << ",\"limb_contact\":" << safe_num(pool.limb_contact_frac[idx])
       << ",\"water_depth\":" << safe_num(water_depth)
       << ",\"shelter\":" << safe_num(shelter_cov)
       << ",\"altitude\":" << safe_num(altitude)
       << ",\"wing_area\":" << safe_num(wing_area)
       << ",\"wing_loading\":" << safe_num(wing_loading)
       << ",\"biome\":" << static_cast<uint32_t>(biome)
       << ",\"mass\":" << safe_num(pool.mass[idx])
       << ",\"radius\":" << safe_num(pool.radius[idx])
       << ",\"com\":[" << safe_num(body.com.x) << "," << safe_num(body.com.y) << "," << safe_num(body.com.z) << "]"
       << ",\"energy\":" << safe_num(pool.energy[idx])
       << ",\"max_energy\":" << safe_num(pool.max_energy[idx])
       << ",\"hp\":" << safe_num(pool.hp[idx])
       << ",\"max_hp\":" << safe_num(pool.max_hp[idx])
       << ",\"biomass\":" << safe_num(pool.biomass[idx])
       << ",\"toxin\":" << safe_num(pool.toxin_load[idx])
       << ",\"oxygen\":" << safe_num(pool.oxygen[idx])
       << ",\"hydration\":" << safe_num(pool.hydration[idx])
       << ",\"flags\":" << static_cast<uint32_t>(pool.flags[idx])
       << ",\"latch_type\":" << static_cast<uint32_t>(pool.latch_type[idx])
       << ",\"carried_object_id\":" << carried_obj_id
       << ",\"stun_ticks\":" << static_cast<uint32_t>(pool.stun_ticks[idx])
       << ",\"web_ticks\":" << static_cast<uint32_t>(pool.web_ticks[idx])
       << ",\"color\":[" << safe_num(pool.color_r[idx]) << "," << safe_num(pool.color_g[idx])
       << "," << safe_num(pool.color_b[idx]) << "," << safe_num(pool.actuators[idx].color_glow) << "]"
       << ",\"traits\":{"
       << "\"diet\":" << safe_num(tr.diet)
       << ",\"toxin_resistance\":" << safe_num(tr.toxin_resistance)
       << ",\"temp_preference\":" << safe_num(tr.temp_preference)
       << ",\"aquatic_terrestrial\":" << safe_num(tr.aquatic_terrestrial)
       << ",\"buoyancy_bias\":" << safe_num(tr.buoyancy_bias)
       << ",\"mutation_rate\":" << safe_num(tr.mutation_rate)
       << ",\"mating_preference\":" << safe_num(tr.mating_preference)
       << ",\"offspring_energy_share\":" << safe_num(tr.offspring_energy_share)
       << ",\"repro_energy_ratio\":" << safe_num(tr.repro_energy_ratio)
       << ",\"growth_energy_ratio\":" << safe_num(tr.growth_energy_ratio)
       << ",\"sociability\":" << safe_num(tr.sociability)
       << ",\"dominance_drive\":" << safe_num(tr.dominance_drive)
       << ",\"parental_care\":" << safe_num(tr.parental_care)
       << ",\"pack_coordination\":" << safe_num(tr.pack_coordination)
       << ",\"sexual_dimorphism\":" << safe_num(tr.sexual_dimorphism)
       << ",\"pattern_type\":" << static_cast<uint32_t>(tr.pattern_type)
       << ",\"pattern_scale\":" << safe_num(tr.pattern_scale)
       << ",\"pattern_contrast\":" << safe_num(tr.pattern_contrast)
       << ",\"oviparity\":" << safe_num(tr.oviparity)
       << ",\"mate_pref_ornament\":" << safe_num(tr.mate_pref_ornament)
       << ",\"mate_pref_song\":" << safe_num(tr.mate_pref_song)
       << ",\"mate_pref_dominance\":" << safe_num(tr.mate_pref_dominance)
       << ",\"mate_selectivity\":" << safe_num(tr.mate_selectivity)
       << ",\"bilateral\":" << (bp.bilateral_symmetry ? "true" : "false")
       << "}"
       << ",\"social\":{"
       << "\"sex\":" << static_cast<uint32_t>(pool.sex[idx])
       << ",\"sex_name\":\"" << sex_name(pool.sex[idx]) << "\""
       << ",\"role\":" << static_cast<uint32_t>(pool.social_role[idx])
       << ",\"role_name\":\"" << social_role_name(pool.social_role[idx]) << "\""
       << ",\"group_id\":" << pool.group_id[idx]
       << ",\"group_size\":" << static_cast<uint32_t>(pool.group_size_cached[idx])
       << ",\"alpha_id\":" << alpha_id
       << ",\"family_id\":" << pool.family_id[idx]
       << ",\"family_parent_id\":" << fam_parent_id
       << ",\"offspring_count\":" << offspring_count
       << ",\"dominance_score\":" << safe_num(pool.dominance_score[idx])
       << ",\"dominance_wins\":" << pool.dominance_wins[idx]
       << ",\"alarm_level\":" << safe_num(pool.alarm_level[idx])
       << ",\"pack_target_id\":" << pack_tgt_id
       << ",\"courtship_display_score\":" << safe_num(pool.courtship_display_score[idx])
       << ",\"courtship_song_score\":" << safe_num(pool.courtship_song_score[idx])
       << "}"
       << ",\"cells\":[";

    for (uint32_t k = 0; k < bp.count; ++k) {
        if (k > 0) os << ",";
        const SegmentGene& sg = bp.segments[k];
        const SegmentPose& pose = body.poses[k];
        const Vec3 lj = pose.local_joint;
        const Vec3 lt = pose.local_tip;
        const Vec3 lm = pose.local_mid();
        const bool grown = body.is_segment_grown(k);
        os << "{\"k\":" << k
           << ",\"parent\":" << static_cast<int>(sg.parent_idx)
           << ",\"side\":" << static_cast<int>(body.segment_side[k])
           << ",\"jx\":" << safe_num(lj.x)
           << ",\"jy\":" << safe_num(lj.y)
           << ",\"jz\":" << safe_num(lj.z)
           << ",\"tx\":" << safe_num(lt.x)
           << ",\"ty\":" << safe_num(lt.y)
           << ",\"tz\":" << safe_num(lt.z)
           << ",\"lx\":" << safe_num(lm.x)
           << ",\"ly\":" << safe_num(lm.y)
           << ",\"lz\":" << safe_num(lm.z)
           << ",\"attach_u\":" << safe_num(sg.attach_u)
           << ",\"attach_yaw\":" << safe_num(sg.attach_yaw)
           << ",\"attach_pitch\":" << safe_num(sg.attach_pitch)
           << ",\"length\":" << safe_num(sg.length)
           << ",\"rx\":" << safe_num(sg.radius_x)
           << ",\"ry\":" << safe_num(sg.radius_y)
           << ",\"rest_pitch\":" << safe_num(sg.rest_pitch)
           << ",\"rest_yaw\":" << safe_num(sg.rest_yaw)
           << ",\"cpg_amp_pitch\":" << safe_num(sg.cpg_amp_pitch)
           << ",\"cpg_amp_yaw\":" << safe_num(sg.cpg_amp_yaw)
           << ",\"cpg_freq\":" << safe_num(sg.cpg_freq_mult)
           << ",\"cpg_phase\":" << safe_num(sg.cpg_phase)
           << ",\"cpg_water_scale\":" << safe_num(sg.cpg_water_scale)
           << ",\"gp_ch\":" << static_cast<uint32_t>(sg.gp_channel)
           << ",\"type\":" << static_cast<uint32_t>(sg.type)
           << ",\"name\":\"" << organ_type_name(sg.type) << "\""
           << ",\"param\":" << static_cast<uint32_t>(sg.param)
           << ",\"grown\":" << (grown ? "true" : "false")
           << ",\"hp\":" << safe_num(grown ? body.segment_hp[k] : 0.0f)
           << ",\"max_hp\":" << safe_num(segment_max_hp(sg)) << "}";
    }
    os << "]";

    // 3D Vision geometry & reading
    const Quat q_root = Quat::from_euler_yxz(pool.yaw[idx], pool.pitch[idx], pool.roll[idx]);
    const Vec3 root_pos{pool.x[idx], pool.y[idx], pool.z[idx]};
    const bool is_dormant = (pool.flags[idx] & kEntityFlagDormant) != 0U;
    const float eye_wd = sim.fields().sample_effective_water_depth(pool.x[idx], pool.y[idx]);
    const float weather_vis = sim.fields().sample_vision_weather_scale(pool.x[idx], pool.y[idx], eye_wd);
    const float max_range = sim.config().eye_vision_range * (is_dormant ? 0.25f : 1.0f) * weather_vis;
    uint64_t target_id = 0ULL;
    if (vis.target_class == VisionTargetClass::Creature &&
        vis.target_dense < pool.count() &&
        vis.target_dense != idx) {
        target_id = pool.id[vis.target_dense];
    }

    os << ",\"vision\":{"
       << "\"distance\":" << safe_num(vis.distance)
       << ",\"rel_angle\":" << safe_num(vis.rel_angle)
       << ",\"rel_pitch\":" << safe_num(vis.rel_pitch)
       << ",\"contrast\":" << safe_num(vis.contrast)
       << ",\"target_class\":" << static_cast<uint32_t>(vis.target_class)
       << ",\"social_rel\":" << static_cast<uint32_t>(vis.social_rel)
       << ",\"target_id\":" << target_id
       << ",\"color\":[" << safe_num(vis.color_r) << "," << safe_num(vis.color_g) << "," << safe_num(vis.color_b) << "]"
       << ",\"max_range\":" << safe_num(max_range)
       << ",\"half_fov\":" << safe_num(sim.config().eye_half_fov)
       << ",\"eyes\":[";
    bool first_eye = true;
    for (uint32_t k = 0; k < bp.count; ++k) {
        if (!body.is_segment_grown(k) || bp.segments[k].type != OrganType::Eye) {
            continue;
        }
        if (!first_eye) os << ",";
        first_eye = false;
        const Vec3 wpos = root_pos + q_root.rotate_vec(body.poses[k].local_mid());
        const Vec3 wdir = (q_root * body.poses[k].local_orient).forward();
        os << "{\"x\":" << safe_num(wpos.x)
           << ",\"y\":" << safe_num(wpos.y)
           << ",\"z\":" << safe_num(wpos.z)
           << ",\"dx\":" << safe_num(wdir.x)
           << ",\"dy\":" << safe_num(wdir.y)
           << ",\"dz\":" << safe_num(wdir.z)
           << ",\"angle\":" << safe_num(std::atan2(wdir.y, wdir.x)) << "}";
    }
    os << "]"
       << ",\"slots\":{"
       << "\"threat\":{\"cls\":" << static_cast<uint32_t>(mvis.threat_or_prey.target_class)
       << ",\"d\":" << safe_num(mvis.threat_or_prey.distance)
       << ",\"ang\":" << safe_num(mvis.threat_or_prey.rel_angle)
       << ",\"rgb\":[" << safe_num(mvis.threat_or_prey.color_r) << ","
       << safe_num(mvis.threat_or_prey.color_g) << "," << safe_num(mvis.threat_or_prey.color_b) << "]}"
       << ",\"mate\":{\"cls\":" << static_cast<uint32_t>(mvis.kin_or_mate.target_class)
       << ",\"d\":" << safe_num(mvis.kin_or_mate.distance)
       << ",\"rel\":" << static_cast<uint32_t>(mvis.kin_or_mate.social_rel) << "}"
       << ",\"obj\":{\"cls\":" << static_cast<uint32_t>(mvis.food_or_hazard.target_class)
       << ",\"d\":" << safe_num(mvis.food_or_hazard.distance) << "}"
       << "}}";

    // Acoustic sensing summary
    os << ",\"acoustics\":{"
       << "\"intensity\":" << safe_num(dbg.nodes[S_SOUND_INTENSITY])
       << ",\"ang\":" << safe_num(dbg.nodes[S_SOUND_ANG])
       << ",\"pitch\":" << safe_num(dbg.nodes[S_SOUND_PITCH])
       << ",\"is_kin\":" << safe_num(dbg.nodes[S_SOUND_IS_KIN])
       << "}";

    // Sparse Plastic CTRNN Brain + Homeostatic Drives + Live Plasticity Diffs
    const uint32_t active_h = std::clamp<uint32_t>(brain.active_hidden, kMinActiveHidden, kMaxActiveHidden);
    const uint32_t syn_n = std::min<uint32_t>(brain.synapse_count, kMaxBrainSynapses);
    os << ",\"brain\":{"
       << "\"synapse_count\":" << syn_n
       << ",\"active_hidden\":" << active_h
       << ",\"reward_mod\":" << safe_num(dbg.last_reward_mod)
       << ",\"mean_plastic_delta\":" << safe_num(dbg.mean_plastic_delta)
       << ",\"drives\":[";
    for (uint32_t d = 0; d < kBrainDriveCount; ++d) {
        if (d > 0) os << ",";
        os << "{\"n\":\"" << brain_drive_name(d) << "\",\"v\":" << safe_num(dbg.drives[d]) << "}";
    }
    os << "],\"hidden_tau\":[";
    for (uint32_t k = 0; k < active_h; ++k) {
        if (k > 0) os << ",";
        os << safe_num(brain.hidden_tau[k]);
    }
    os << "],\"nodes\":[";
    for (uint8_t n = 0; n < kBrainTotalNodes; ++n) {
        if (n > 0) os << ",";
        os << "{\"i\":" << static_cast<uint32_t>(n)
           << ",\"n\":\"" << brain_node_name(n) << "\""
           << ",\"v\":" << safe_num(dbg.nodes[n]) << "}";
    }
    os << "],\"synapses\":[";
    for (uint32_t s = 0; s < syn_n; ++s) {
        if (s > 0) os << ",";
        const BrainSynapse& sy = brain.synapses[s];
        const float bw = brain_decode_weight(sy.weight_q);
        const float lw = bstate.live_weight(s);
        os << "{\"s\":" << static_cast<uint32_t>(sy.src)
           << ",\"d\":" << static_cast<uint32_t>(sy.dst)
           << ",\"bw\":" << safe_num(bw)
           << ",\"lw\":" << safe_num(lw)
           << ",\"p\":" << safe_num(brain_decode_plastic(sy.plastic_q))
           << ",\"r\":" << static_cast<uint32_t>(synapse_rule(sy))
           << ",\"en\":" << (synapse_enabled(sy) ? 1U : 0U) << "}";
    }
    os << "]}}";
    return os.str();
}

std::string encode_analytics_json(
    const SimStats& st,
    float measured_tps,
    bool paused,
    bool turbo,
    uint8_t speed_x10
) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "{\"type\":\"analytics\""
       << ",\"tick\":" << st.tick
       << ",\"paused\":" << (paused ? "true" : "false")
       << ",\"turbo\":" << (turbo ? "true" : "false")
       << ",\"speed_x10\":" << static_cast<uint32_t>(speed_x10)
       << ",\"tps\":" << safe_num(measured_tps)
       << ",\"alive\":" << st.alive_entities
       << ",\"cells\":" << st.total_cells
       << ",\"dormant\":" << st.dormant_entities
       << ",\"spores\":" << st.spore_entities
       << ",\"latched\":" << st.latched_entities
       << ",\"extant_species\":" << st.extant_species
       << ",\"total_species\":" << st.total_species
       << ",\"extinct_species\":" << st.extinct_species
       << ",\"max_gen\":" << st.max_generation
       << ",\"births_asex\":" << st.total_asexual_births
       << ",\"births_sex\":" << st.total_sexual_births
       << ",\"spores_launched\":" << st.total_spores_launched
       << ",\"abio_spawns\":" << st.total_abiogenesis_spawns
       << ",\"deaths\":" << st.total_deaths
       << ",\"mutations\":" << st.total_mutations
       << ",\"dissolved\":" << safe_num(st.dissolved_nutrient)
       << ",\"plant\":" << safe_num(st.plant_biomass)
       << ",\"detritus\":" << safe_num(st.detritus)
       << ",\"entity_bio\":" << safe_num(st.entity_biomass)
       << ",\"total_matter\":" << safe_num(st.total_matter)
       << ",\"mean_energy\":" << safe_num(st.mean_energy)
       << ",\"mean_gp_len\":" << safe_num(st.mean_genome_length)
       << ",\"mean_mut\":" << safe_num(st.mean_mutation_rate)
       << ",\"mean_diet\":" << safe_num(st.mean_diet)
       << ",\"mean_tox_res\":" << safe_num(st.mean_toxin_resistance)
       << ",\"mean_temp_pref\":" << safe_num(st.mean_temp_preference)
       << ",\"mean_mating\":" << safe_num(st.mean_mating_preference)
       << ",\"mean_cells\":" << safe_num(st.mean_cells_per_entity)
       << ",\"mean_o2\":" << safe_num(st.mean_oxygen)
       << ",\"mean_hyd\":" << safe_num(st.mean_hydration)
       << ",\"mean_aq_terr\":" << safe_num(st.mean_aquatic_terrestrial)
       << ",\"sun\":" << safe_num(st.global_sunlight)
       << ",\"temp_off\":" << safe_num(st.global_temp_offset)
       << ",\"day_phase\":" << safe_num(st.day_phase)
       << ",\"season_phase\":" << safe_num(st.season_phase)
       << ",\"weather_kind\":" << static_cast<uint32_t>(st.current_weather_kind)
       << ",\"wind_speed\":" << safe_num(st.mean_wind_speed)
       << ",\"habitat\":["
       << st.habitat_aquatic << ","
       << st.habitat_amphibious << ","
       << st.habitat_terrestrial << "]"
       << ",\"habitat_aerial\":" << st.habitat_aerial
       << ",\"micro_fauna\":" << st.micro_fauna_count
       << ",\"micro_guilds\":["
       << st.micro_insects << ","
       << st.micro_beetles << ","
       << st.micro_plankton << "]"
       << ",\"micro_bio\":" << safe_num(st.micro_fauna_biomass)
       << ",\"world_objects\":" << st.world_objects_count
       << ",\"carcasses\":" << st.carcass_count
       << ",\"eggs\":" << st.egg_count
       << ",\"food_caches\":" << st.food_cache_count
       << ",\"world_objects_bio\":" << safe_num(st.world_objects_biomass)
       << ",\"eggs_laid\":" << st.total_eggs_laid
       << ",\"eggs_hatched\":" << st.total_eggs_hatched
       << ",\"eggs_eaten\":" << st.total_eggs_eaten
       << ",\"carcasses_spawned\":" << st.total_carcasses_spawned
       << ",\"sea_z\":" << safe_num(st.effective_sea_level_z)
       << ",\"trophic\":["
       << st.trophic_autotrophs << ","
       << st.trophic_herbivores << ","
       << st.trophic_omnivores << ","
       << st.trophic_carnivores << ","
       << st.trophic_parasites << ","
       << st.trophic_scavengers << "]"
       << ",\"cell_counts\":[";
    for (uint32_t t = 0; t < kCellTypeCount; ++t) {
        if (t > 0) os << ",";
        os << st.cell_type_counts[t];
    }
    os << "]"
       << ",\"active_groups\":" << st.active_groups
       << ",\"grouped_entities\":" << st.grouped_entities
       << ",\"alphas\":" << st.alpha_entities
       << ",\"bonded_juveniles\":" << st.bonded_juveniles
       << ",\"sex_counts\":[" << st.sex_hermaphrodite << "," << st.sex_male << "," << st.sex_female << "]"
       << ",\"dom_contests\":" << st.total_dominance_contests
       << ",\"pack_kills\":" << st.total_pack_kills
       << ",\"parental_feeds\":" << st.total_parental_feeds
       << ",\"mean_sociability\":" << safe_num(st.mean_sociability)
       << ",\"mean_dom_drive\":" << safe_num(st.mean_dominance_drive)
       << ",\"mean_parental_care\":" << safe_num(st.mean_parental_care)
       << ",\"mean_pack_coord\":" << safe_num(st.mean_pack_coordination)
       << ",\"mean_dimorphism\":" << safe_num(st.mean_sexual_dimorphism)
       << ",\"mean_plastic_delta\":" << safe_num(st.mean_brain_plasticity_delta)
       << ",\"active_acoustics\":" << st.active_acoustic_events
       << ",\"active_effects\":" << st.active_world_effects
       << ",\"courtship_matings\":" << st.total_courtship_matings
       << ",\"symbiotic_cleanings\":" << st.total_symbiotic_cleanings
       << ",\"cultural_imitations\":" << st.total_cultural_imitations
       << ",\"mean_mate_selectivity\":" << safe_num(st.mean_mate_selectivity)
       << ",\"mean_courtship_score\":" << safe_num(st.mean_courtship_score)
       << "}";
    return os.str();
}

std::string encode_phylogeny_json(const Simulation& sim, uint32_t max_clades) {
    const auto& all = sim.phylogeny().all_species();
    std::vector<const SpeciesRecord*> sorted;
    sorted.reserve(all.size());
    for (const auto& rec : all) {
        sorted.push_back(&rec);
    }

    // Prioritize extant clades by alive_count desc, then notable extinct clades by peak_population desc.
    std::sort(sorted.begin(), sorted.end(), [](const SpeciesRecord* a, const SpeciesRecord* b) {
        const bool ea = a->alive_count > 0U;
        const bool eb = b->alive_count > 0U;
        if (ea != eb) return ea;
        if (ea && a->alive_count != b->alive_count) return a->alive_count > b->alive_count;
        if (a->peak_population != b->peak_population) return a->peak_population > b->peak_population;
        return a->species_id < b->species_id;
    });

    if (sorted.size() > max_clades) {
        sorted.resize(max_clades);
    }

    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\"type\":\"phylogeny\",\"tick\":" << sim.tick()
       << ",\"total\":" << all.size()
       << ",\"extant\":" << sim.phylogeny().extant_species_count()
       << ",\"clades\":[";
    for (size_t i = 0; i < sorted.size(); ++i) {
        if (i > 0) os << ",";
        const SpeciesRecord& r = *sorted[i];
        const auto& tr = r.representative.traits;
        os << "{\"id\":" << r.species_id
           << ",\"parent\":" << r.parent_species_id
           << ",\"founded\":" << r.founded_tick
           << ",\"extinct\":" << r.extinct_tick
           << ",\"alive\":" << r.alive_count
           << ",\"peak\":" << r.peak_population
           << ",\"births\":" << r.total_births
           << ",\"deaths\":" << r.total_deaths
           << ",\"gen\":" << r.max_generation
           << ",\"cells\":" << static_cast<uint32_t>(r.representative.blueprint.count)
           << ",\"gp\":" << static_cast<uint32_t>(r.representative.brain.synapse_count)
           << ",\"diet\":" << safe_num(tr.diet)
           << ",\"aq_terr\":" << safe_num(tr.aquatic_terrestrial)
           << ",\"rgb\":[" << safe_num(tr.base_r) << "," << safe_num(tr.base_g) << "," << safe_num(tr.base_b) << "]}";
    }
    os << "]}";
    return os.str();
}

} // namespace cc
