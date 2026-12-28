#include "cc/protocol.hpp"
#include "cc/net_utils.hpp"

#include <algorithm>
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

[[nodiscard]] inline int8_t quant_i8(float v, float max_abs) noexcept {
    if (!std::isfinite(v) || max_abs <= 1e-6f) {
        return 0;
    }
    const float t = std::clamp(v / max_abs, -1.0f, 1.0f);
    return static_cast<int8_t>(std::lround(t * 127.0f));
}

[[nodiscard]] inline int16_t quant_coord_q32(float v) noexcept {
    if (!std::isfinite(v)) {
        return 0;
    }
    const float s = std::clamp(v * 32.0f, -32767.0f, 32767.0f);
    return static_cast<int16_t>(std::lround(s));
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

    const CycleState& cyc = sim.fields().cycle_state();
    snap.global_sunlight = cyc.global_sunlight;
    snap.global_temp_offset = cyc.global_temp_offset;
    snap.day_phase = cyc.day_phase;
    snap.season_phase = cyc.season_phase;

    const EntityPool& pool = sim.entities();
    const uint32_t n = pool.count();
    snap.entities.reserve(n);
    snap.cells.reserve(static_cast<size_t>(n) * 4U);

    for (uint32_t i = 0; i < n; ++i) {
        const BodyBlueprint& bp = pool.blueprint[i];
        const BodyState& body = pool.body[i];

        SnapshotEntity se{};
        se.id = pool.id[i];
        se.species_id = pool.species_id[i];
        se.grown_mask = body.grown_mask;
        se.x = pool.x[i];
        se.y = pool.y[i];
        se.angle_q = quant_angle(pool.yaw[i]);
        se.r = quant_u8(pool.color_r[i], 0.0f, 1.0f);
        se.g = quant_u8(pool.color_g[i], 0.0f, 1.0f);
        se.b = quant_u8(pool.color_b[i], 0.0f, 1.0f);
        se.glow = quant_u8(pool.actuators[i].color_glow, 0.0f, 1.0f);

        const uint8_t lt = static_cast<uint8_t>(pool.latch_type[i]) & 0x03U;
        se.flags = static_cast<uint8_t>((pool.flags[i] & 0x0FU) | (lt << 4));
        se.hp_u8 = quant_u8(pool.hp[i] / std::max(pool.max_hp[i], 1e-4f), 0.0f, 1.0f);
        se.bp_count = bp.count;
        se.grown_count = body.grown_count;
        const float core_rad = segment_bounding_radius(bp.segments[0]);
        se.cell_radius_x10 = static_cast<uint8_t>(
            std::clamp<int>(static_cast<int>(std::lround(core_rad * 10.0f)), 5, 255)
        );
        se.cell_offset = static_cast<uint32_t>(snap.cells.size());

        uint32_t h = 2166136261U;
        h = fnv1a_32_mix(h, se.species_id);
        h = fnv1a_32_mix(h, body.grown_mask);
        h = fnv1a_32_mix(h, static_cast<uint32_t>(bp.count) | (static_cast<uint32_t>(se.cell_radius_x10) << 8));

        uint8_t emitted = 0U;
        for (uint32_t k = 0; k < bp.count; ++k) {
            if (!body.is_segment_grown(k)) {
                continue;
            }
            const SegmentGene& sg = bp.segments[k];
            const Vec3 lm = body.poses[k].local_mid();
            const Vec3 lf = body.poses[k].local_orient.forward();
            const float local_ang = std::atan2(lf.y, lf.x);
            const uint8_t ori6 = static_cast<uint8_t>(
                (static_cast<int>(std::lround(local_ang / (kTwoPi / 6.0f))) % 6 + 6) % 6
            );
            SnapshotCell sc{};
            sc.lx_q = quant_coord_q32(lm.x);
            sc.ly_q = quant_coord_q32(lm.y);
            sc.cell_type = static_cast<uint8_t>(sg.type);
            sc.orientation = ori6;
            // Quantize segment HP to 16 levels in struct hash to avoid spamming struct updates on tiny regen ticks.
            const uint8_t hp_u8 = quant_u8(body.segment_hp[k] / std::max(segment_max_hp(sg), 1e-4f), 0.0f, 1.0f);
            sc.hp_u8 = hp_u8;
            sc.param = sg.param;
            snap.cells.push_back(sc);
            ++emitted;

            const uint32_t packed_xy = (static_cast<uint32_t>(static_cast<uint16_t>(sc.lx_q)) << 16) |
                                       static_cast<uint32_t>(static_cast<uint16_t>(sc.ly_q));
            const uint32_t packed_meta = static_cast<uint32_t>(sc.cell_type) |
                                         (static_cast<uint32_t>(sc.orientation) << 8) |
                                         (static_cast<uint32_t>(hp_u8 >> 4) << 16) |
                                         (static_cast<uint32_t>(sc.param) << 24);
            h = fnv1a_32_mix(h, packed_xy);
            h = fnv1a_32_mix(h, packed_meta);
        }
        se.grown_count = emitted;
        se.struct_hash = h;
        snap.entities.push_back(se);

        if (pool.latch_type[i] != LatchType::None) {
            const float cos_a = std::cos(pool.yaw[i]);
            const float sin_a = std::sin(pool.yaw[i]);
            const uint8_t lcell = pool.latch_local_cell[i];
            float ax = pool.x[i];
            float ay = pool.y[i];
            if (lcell < bp.count && body.is_segment_grown(lcell)) {
                const Vec3 lm = body.poses[lcell].local_mid();
                const Vec2 off = local_to_world_offset(lm.x, lm.y, cos_a, sin_a);
                ax += off.x;
                ay += off.y;
            }
            float bx = pool.latch_anchor_x[i];
            float by = pool.latch_anchor_y[i];
            if (pool.latch_type[i] == LatchType::Host) {
                const uint32_t host_idx = pool.resolve_dense(pool.latch_target[i]);
                if (host_idx != EntityHandle::kInvalidSlot) {
                    const uint8_t hcell = pool.latch_host_cell[i];
                    bx = pool.x[host_idx];
                    by = pool.y[host_idx];
                    if (hcell < pool.blueprint[host_idx].count && pool.body[host_idx].is_segment_grown(hcell)) {
                        const float hcos = std::cos(pool.yaw[host_idx]);
                        const float hsin = std::sin(pool.yaw[host_idx]);
                        const Vec3 hlm = pool.body[host_idx].poses[hcell].local_mid();
                        const Vec2 hoff = local_to_world_offset(hlm.x, hlm.y, hcos, hsin);
                        bx += hoff.x;
                        by += hoff.y;
                    }
                }
            }
            snap.latches.push_back(SnapshotLatch{
                pool.id[i], ax, ay, bx, by, static_cast<uint8_t>(pool.latch_type[i])
            });
        }
    }

    return snap;
}

std::vector<uint8_t> DeltaEncoderState::encode_delta(const FrameSnapshot& snap, bool force_keyframe) {
    const bool is_keyframe = force_keyframe || needs_keyframe_ || (snap.world_epoch != last_epoch_);
    if (is_keyframe) {
        known_.clear();
        last_epoch_ = snap.world_epoch;
        needs_keyframe_ = false;
    }

    ++frame_seq_;
    const uint32_t seq = frame_seq_;

    std::vector<uint64_t> removed_ids;
    std::vector<uint32_t> struct_indices;
    std::vector<uint32_t> kin_indices;
    struct_indices.reserve(is_keyframe ? snap.entities.size() : (snap.entities.size() / 16U + 8U));
    kin_indices.reserve(snap.entities.size());

    for (uint32_t idx = 0; idx < snap.entities.size(); ++idx) {
        const SnapshotEntity& se = snap.entities[idx];
        const uint32_t rgba = (static_cast<uint32_t>(se.r)) |
                              (static_cast<uint32_t>(se.g) << 8) |
                              (static_cast<uint32_t>(se.b) << 16) |
                              (static_cast<uint32_t>(se.glow) << 24);

        auto it = known_.find(se.id);
        if (it == known_.end()) {
            struct_indices.push_back(idx);
            kin_indices.push_back(idx);
            known_.emplace(se.id, ClientTrackedEntity{
                se.struct_hash, se.x, se.y, se.angle_q, rgba, se.flags, se.hp_u8, seq
            });
        } else {
            ClientTrackedEntity& tr = it->second;
            tr.last_seen_seq = seq;
            if (tr.struct_hash != se.struct_hash) {
                struct_indices.push_back(idx);
                tr.struct_hash = se.struct_hash;
            }
            const bool kin_changed =
                is_keyframe ||
                std::abs(tr.x - se.x) > 0.02f ||
                std::abs(tr.y - se.y) > 0.02f ||
                std::abs(static_cast<int>(tr.angle_q) - static_cast<int>(se.angle_q)) > 12 ||
                tr.rgba_packed != rgba ||
                tr.flags != se.flags ||
                tr.hp_u8 != se.hp_u8;
            if (kin_changed) {
                kin_indices.push_back(idx);
                tr.x = se.x;
                tr.y = se.y;
                tr.angle_q = se.angle_q;
                tr.rgba_packed = rgba;
                tr.flags = se.flags;
                tr.hp_u8 = se.hp_u8;
            }
        }
    }

    if (!is_keyframe) {
        for (auto it = known_.begin(); it != known_.end();) {
            if (it->second.last_seen_seq != seq) {
                removed_ids.push_back(it->first);
                it = known_.erase(it);
            } else {
                ++it;
            }
        }
    }

    size_t struct_bytes = 0;
    for (uint32_t idx : struct_indices) {
        struct_bytes += 16U + static_cast<size_t>(snap.entities[idx].grown_count) * 8U;
    }
    const size_t total_size =
        4U + 40U +
        4U + removed_ids.size() * 8U +
        4U + struct_bytes +
        4U + kin_indices.size() * 24U +
        4U + snap.latches.size() * 25U;

    ByteWriter w(total_size);

    // 4-byte common header
    w.u8(static_cast<uint8_t>(WireMsgType::FrameDelta));
    w.u8(kWireProtocolVersion);
    const uint8_t sim_flags =
        (snap.paused ? 1U : 0U) |
        (snap.turbo ? 2U : 0U) |
        (is_keyframe ? 4U : 0U) |
        (snap.terrain_dirty ? 8U : 0U);
    w.u8(sim_flags);
    w.u8(snap.speed_x10);

    // Frame metadata (40 bytes)
    w.u64(snap.tick);
    w.u32(seq);
    w.u32(snap.world_epoch);
    w.f32(snap.measured_tps);
    w.f32(snap.global_sunlight);
    w.f32(snap.global_temp_offset);
    w.f32(snap.day_phase);
    w.f32(snap.season_phase);
    w.u32(static_cast<uint32_t>(snap.entities.size()));

    // Section A: Removed IDs
    w.u32(static_cast<uint32_t>(removed_ids.size()));
    for (uint64_t rid : removed_ids) {
        w.u64(rid);
    }

    // Section B: Added / Structurally Changed Entities
    w.u32(static_cast<uint32_t>(struct_indices.size()));
    for (uint32_t idx : struct_indices) {
        const SnapshotEntity& se = snap.entities[idx];
        w.u64(se.id);
        w.u32(se.species_id);
        w.u8(se.grown_count);
        w.u8(se.cell_radius_x10);
        w.u16(0U); // padding / alignment
        for (uint32_t c = 0; c < se.grown_count; ++c) {
            const SnapshotCell& sc = snap.cells[se.cell_offset + c];
            w.i16(sc.lx_q);
            w.i16(sc.ly_q);
            w.u8(sc.cell_type);
            w.u8(sc.orientation);
            w.u8(sc.hp_u8);
            w.u8(sc.param);
        }
    }

    // Section C: Kinematic / Visual State Updates (24 bytes each)
    w.u32(static_cast<uint32_t>(kin_indices.size()));
    for (uint32_t idx : kin_indices) {
        const SnapshotEntity& se = snap.entities[idx];
        w.u64(se.id);
        w.f32(se.x);
        w.f32(se.y);
        w.i16(se.angle_q);
        w.u8(se.r);
        w.u8(se.g);
        w.u8(se.b);
        w.u8(se.glow);
        w.u8(se.flags);
        w.u8(se.hp_u8);
    }

    // Section D: Active Latch Tethers (25 bytes each)
    w.u32(static_cast<uint32_t>(snap.latches.size()));
    for (const SnapshotLatch& l : snap.latches) {
        w.u64(l.id);
        w.f32(l.ax);
        w.f32(l.ay);
        w.f32(l.bx);
        w.f32(l.by);
        w.u8(l.latch_type);
    }

    return std::move(w.buf);
}

std::vector<uint8_t> encode_world_init(const Simulation& sim, uint32_t world_epoch) {
    const WorldConfig& cfg = sim.config();
    const FieldGrid& fg = sim.fields();
    const uint32_t gw = fg.width();
    const uint32_t gh = fg.height();
    const size_t n = static_cast<size_t>(gw) * static_cast<size_t>(gh);

    float max_flow = 0.0f;
    const auto& fvx = fg.flow_vx();
    const auto& fvy = fg.flow_vy();
    for (size_t i = 0; i < n; ++i) {
        max_flow = std::max(max_flow, std::max(std::abs(fvx[i]), std::abs(fvy[i])));
    }
    if (max_flow < 1e-4f) {
        max_flow = 1.0f;
    }

    ByteWriter w(92U + n * 4U);

    // 4-byte common header
    w.u8(static_cast<uint8_t>(WireMsgType::WorldInit));
    w.u8(kWireProtocolVersion);
    w.u8(static_cast<uint8_t>(cfg.topology));
    const uint8_t cfg_flags =
        (cfg.enable_ecology ? 1U : 0U) |
        (cfg.enable_reproduction ? 2U : 0U);
    w.u8(cfg_flags);

    w.u32(world_epoch);
    w.u64(cfg.seed);
    w.f32(cfg.world_width);
    w.f32(cfg.world_height);
    w.u32(gw);
    w.u32(gh);
    w.f32(cfg.hex_cell_radius);
    w.f32(cfg.eye_vision_range);
    w.f32(cfg.eye_half_fov);
    w.f32(cfg.base_temperature);
    w.f32(cfg.temp_season_amp);
    w.f32(cfg.temp_day_amp);
    w.f32(cfg.plant_growth_rate);
    w.f32(cfg.plant_carrying_capacity);
    w.f32(cfg.current_strength);
    w.f32(cfg.mutation_rate_scale);
    w.u32(cfg.abiogenesis_floor);
    w.u32(cfg.max_entities);
    w.u32(static_cast<uint32_t>(cfg.day_length_ticks));
    w.u32(static_cast<uint32_t>(cfg.season_length_ticks));
    w.f32(max_flow);

    // Static / terrain grid arrays: rock_mask[n], elevation_u8[n], flow_vx_i8[n], flow_vy_i8[n]
    const auto& rocks = fg.rock_mask();
    const auto& elev = fg.elevation();
    w.bytes(rocks.data(), n);
    const float elev_max = std::max(cfg.terrain_height_scale, 1e-4f);
    for (size_t i = 0; i < n; ++i) {
        w.u8(quant_u8(elev[i], 0.0f, elev_max));
    }
    for (size_t i = 0; i < n; ++i) {
        w.i8(quant_i8(fvx[i], max_flow));
    }
    for (size_t i = 0; i < n; ++i) {
        w.i8(quant_i8(fvy[i], max_flow));
    }

    return std::move(w.buf);
}

std::vector<uint8_t> encode_field_snapshot(const Simulation& sim, uint8_t layer_mask) {
    const FieldGrid& fg = sim.fields();
    const WorldConfig& cfg = sim.config();
    const uint32_t gw = fg.width();
    const uint32_t gh = fg.height();
    const size_t n = static_cast<size_t>(gw) * static_cast<size_t>(gh);

    size_t total = 20U;
    for (uint32_t bit = 0; bit < 7; ++bit) {
        if ((layer_mask & (1U << bit)) != 0U) {
            total += n;
        }
    }
    if ((layer_mask & kFieldLayerTerrain) != 0U) {
        total += 4U + 4U * n;
    }

    ByteWriter w(total);
    w.u8(static_cast<uint8_t>(WireMsgType::FieldSnapshot));
    w.u8(kWireProtocolVersion);
    w.u8(layer_mask);
    w.u8(0U);
    w.u32(gw);
    w.u32(gh);
    w.u64(sim.tick());

    if ((layer_mask & kFieldLayerPlant) != 0U) {
        const float cap = std::max(0.25f, cfg.plant_carrying_capacity);
        const auto& arr = fg.plant_biomass();
        for (size_t i = 0; i < n; ++i) {
            w.u8(quant_u8(arr[i], 0.0f, cap));
        }
    }
    if ((layer_mask & kFieldLayerNutrient) != 0U) {
        const auto& arr = fg.dissolved_nutrient();
        for (size_t i = 0; i < n; ++i) {
            w.u8(quant_u8(arr[i], 0.0f, 3.0f));
        }
    }
    if ((layer_mask & kFieldLayerDetritus) != 0U) {
        const auto& arr = fg.detritus();
        for (size_t i = 0; i < n; ++i) {
            w.u8(quant_u8(arr[i], 0.0f, 2.5f));
        }
    }
    if ((layer_mask & kFieldLayerTemperature) != 0U) {
        const auto& arr = fg.temperature();
        for (size_t i = 0; i < n; ++i) {
            w.u8(quant_u8(arr[i], -15.0f, 55.0f));
        }
    }
    for (uint32_t ch = 0; ch < 3; ++ch) {
        if ((layer_mask & (kFieldLayerPhero0 << ch)) != 0U) {
            const auto& arr = fg.pheromone(ch);
            for (size_t i = 0; i < n; ++i) {
                w.u8(quant_u8(arr[i], 0.0f, 1.5f));
            }
        }
    }
    if ((layer_mask & kFieldLayerTerrain) != 0U) {
        float max_flow = 0.0f;
        const auto& fvx = fg.flow_vx();
        const auto& fvy = fg.flow_vy();
        for (size_t i = 0; i < n; ++i) {
            max_flow = std::max(max_flow, std::max(std::abs(fvx[i]), std::abs(fvy[i])));
        }
        if (max_flow < 1e-4f) {
            max_flow = 1.0f;
        }
        w.f32(max_flow);
        const auto& rocks = fg.rock_mask();
        const auto& elev = fg.elevation();
        w.bytes(rocks.data(), n);
        const float elev_max = std::max(cfg.terrain_height_scale, 1e-4f);
        for (size_t i = 0; i < n; ++i) {
            w.u8(quant_u8(elev[i], 0.0f, elev_max));
        }
        for (size_t i = 0; i < n; ++i) {
            w.i8(quant_i8(fvx[i], max_flow));
        }
        for (size_t i = 0; i < n; ++i) {
            w.i8(quant_i8(fvy[i], max_flow));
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
    const GpProgram& prog = pool.brain[idx];
    const VisionReading& vis = pool.vision[idx];

    GpVmDebugState dbg{};
    (void)sim.evaluate_entity_gp_debug(idx, dbg);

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
       << ",\"mass\":" << safe_num(pool.mass[idx])
       << ",\"radius\":" << safe_num(pool.radius[idx])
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
       << ",\"bilateral\":" << (bp.bilateral_symmetry ? "true" : "false")
       << "}"
       << ",\"cells\":[";

    for (uint32_t k = 0; k < bp.count; ++k) {
        if (k > 0) os << ",";
        const SegmentGene& sg = bp.segments[k];
        const Vec3 lm = body.poses[k].local_mid();
        const bool grown = body.is_segment_grown(k);
        os << "{\"k\":" << k
           << ",\"parent\":" << static_cast<int>(sg.parent_idx)
           << ",\"lx\":" << safe_num(lm.x)
           << ",\"ly\":" << safe_num(lm.y)
           << ",\"lz\":" << safe_num(lm.z)
           << ",\"length\":" << safe_num(sg.length)
           << ",\"rx\":" << safe_num(sg.radius_x)
           << ",\"ry\":" << safe_num(sg.radius_y)
           << ",\"type\":" << static_cast<uint32_t>(sg.type)
           << ",\"name\":\"" << organ_type_name(sg.type) << "\""
           << ",\"param\":" << static_cast<uint32_t>(sg.param)
           << ",\"grown\":" << (grown ? "true" : "false")
           << ",\"hp\":" << safe_num(grown ? body.segment_hp[k] : 0.0f)
           << ",\"max_hp\":" << safe_num(segment_max_hp(sg)) << "}";
    }
    os << "]";

    // Vision geometry & reading
    const float cos_a = std::cos(pool.yaw[idx]);
    const float sin_a = std::sin(pool.yaw[idx]);
    const bool is_dormant = (pool.flags[idx] & kEntityFlagDormant) != 0U;
    const float max_range = sim.config().eye_vision_range * (is_dormant ? 0.25f : 1.0f);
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
        const Vec3 lm = body.poses[k].local_mid();
        const Vec3 lf = body.poses[k].local_orient.forward();
        const Vec2 woff = local_to_world_offset(lm.x, lm.y, cos_a, sin_a);
        const Vec2 wdir = local_to_world_offset(lf.x, lf.y, cos_a, sin_a);
        os << "{\"x\":" << safe_num(pool.x[idx] + woff.x)
           << ",\"y\":" << safe_num(pool.y[idx] + woff.y)
           << ",\"angle\":" << safe_num(std::atan2(wdir.y, wdir.x)) << "}";
    }
    os << "]}";

    // Linear GP disassembly + live 64-register readout
    os << ",\"gp\":{"
       << "\"length\":" << static_cast<uint32_t>(prog.length)
       << ",\"steps\":" << dbg.steps_executed
       << ",\"end_pc\":" << dbg.end_pc
       << ",\"code\":[";
    const uint32_t n_inst = std::min<uint32_t>(prog.length, kMaxGpInstructions);
    for (uint32_t pc = 0; pc < n_inst; ++pc) {
        if (pc > 0) os << ",";
        os << "\"" << json_escape(disassemble_instruction(prog.code[pc], pc)) << "\"";
    }
    os << "],\"regs\":[";
    for (uint8_t r = 0; r < kGpTotalRegs; ++r) {
        if (r > 0) os << ",";
        os << "{\"i\":" << static_cast<uint32_t>(r)
           << ",\"n\":\"" << gp_register_name(r) << "\""
           << ",\"v\":" << safe_num(dbg.regs[r]) << "}";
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
       << ",\"sun\":" << safe_num(st.global_sunlight)
       << ",\"temp_off\":" << safe_num(st.global_temp_offset)
       << ",\"day_phase\":" << safe_num(st.day_phase)
       << ",\"season_phase\":" << safe_num(st.season_phase)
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
    os << "]}";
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
           << ",\"gp\":" << static_cast<uint32_t>(r.representative.program.length)
           << ",\"diet\":" << safe_num(tr.diet)
           << ",\"rgb\":[" << safe_num(tr.base_r) << "," << safe_num(tr.base_g) << "," << safe_num(tr.base_b) << "]}";
    }
    os << "]}";
    return os.str();
}

} // namespace cc
