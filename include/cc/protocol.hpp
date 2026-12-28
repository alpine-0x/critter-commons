#pragma once

#include "cc/simulation.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cc {

// Binary WebSocket wire protocol version & message types (little-endian).
constexpr uint8_t kWireProtocolVersion = 1U;

enum class WireMsgType : uint8_t {
    WorldInit = 0x01,
    FrameDelta = 0x02,
    FieldSnapshot = 0x03,
};

// Bitmask for MSG_FIELD_SNAPSHOT layers.
constexpr uint8_t kFieldLayerPlant = 1U << 0;
constexpr uint8_t kFieldLayerNutrient = 1U << 1;
constexpr uint8_t kFieldLayerDetritus = 1U << 2;
constexpr uint8_t kFieldLayerTemperature = 1U << 3;
constexpr uint8_t kFieldLayerPhero0 = 1U << 4;
constexpr uint8_t kFieldLayerPhero1 = 1U << 5;
constexpr uint8_t kFieldLayerPhero2 = 1U << 6;
constexpr uint8_t kFieldLayerTerrain = 1U << 7; // rock_mask + elevation + flow

// Compact per-cell wire descriptor (8 bytes).
struct SnapshotCell {
    int16_t lx_q = 0;       // local CoM-relative X * 32
    int16_t ly_q = 0;       // local CoM-relative Y * 32
    uint8_t cell_type = 0;  // 0..11
    uint8_t orientation = 0;// 0..5
    uint8_t hp_u8 = 255;    // [0..255]
    uint8_t param = 0;
};

struct SnapshotEntity {
    uint64_t id = 0;
    uint32_t species_id = 0;
    uint32_t struct_hash = 0;
    uint32_t grown_mask = 0;
    float x = 0.0f;
    float y = 0.0f;
    int16_t angle_q = 0;
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t glow = 0;
    uint8_t flags = 0;       // low 4 bits: entity flags, bits 4..5: latch_type
    uint8_t hp_u8 = 255;
    uint8_t bp_count = 1;
    uint8_t grown_count = 1;
    uint8_t cell_radius_x10 = 35;
    uint32_t cell_offset = 0; // Index into FrameSnapshot::cells
};

struct SnapshotLatch {
    uint64_t id = 0;
    float ax = 0.0f;
    float ay = 0.0f;
    float bx = 0.0f;
    float by = 0.0f;
    uint8_t latch_type = 0;
};

struct FrameSnapshot {
    uint64_t tick = 0;
    uint32_t world_epoch = 0;
    bool paused = false;
    bool turbo = false;
    bool terrain_dirty = false;
    uint8_t speed_x10 = 10;
    float measured_tps = 0.0f;
    float global_sunlight = 1.0f;
    float global_temp_offset = 0.0f;
    float day_phase = 0.0f;
    float season_phase = 0.0f;

    std::vector<SnapshotEntity> entities;
    std::vector<SnapshotCell> cells;
    std::vector<SnapshotLatch> latches;
};

// Captures an immutable snapshot of all living entities & cells for network streaming.
[[nodiscard]] FrameSnapshot capture_frame_snapshot(
    const Simulation& sim,
    uint32_t world_epoch,
    bool paused,
    bool turbo,
    uint8_t speed_x10,
    float measured_tps,
    bool terrain_dirty
);

// Per-client delta compression state for MSG_FRAME_DELTA.
struct ClientTrackedEntity {
    uint32_t struct_hash = 0;
    float x = 0.0f;
    float y = 0.0f;
    int16_t angle_q = 0;
    uint32_t rgba_packed = 0;
    uint8_t flags = 0;
    uint8_t hp_u8 = 0;
    uint32_t last_seen_seq = 0;
};

class DeltaEncoderState {
public:
    void reset() {
        known_.clear();
        frame_seq_ = 0;
        last_epoch_ = 0;
        needs_keyframe_ = true;
    }

    void mark_needs_keyframe() noexcept { needs_keyframe_ = true; }
    [[nodiscard]] bool needs_keyframe() const noexcept { return needs_keyframe_; }

    // Encodes a binary MSG_FRAME_DELTA (or keyframe if needs_keyframe / epoch changed).
    [[nodiscard]] std::vector<uint8_t> encode_delta(const FrameSnapshot& snap, bool force_keyframe = false);

private:
    std::unordered_map<uint64_t, ClientTrackedEntity> known_;
    uint32_t frame_seq_ = 0;
    uint32_t last_epoch_ = 0;
    bool needs_keyframe_ = true;
};

// Encodes binary MSG_WORLD_INIT (world metadata + terrain + curl flow).
[[nodiscard]] std::vector<uint8_t> encode_world_init(const Simulation& sim, uint32_t world_epoch);

// Encodes binary MSG_FIELD_SNAPSHOT for the selected layer bitmask.
[[nodiscard]] std::vector<uint8_t> encode_field_snapshot(const Simulation& sim, uint8_t layer_mask);

// Encodes JSON messages for low-frequency structured telemetry & deep GP debugging.
[[nodiscard]] std::string encode_inspector_json(const Simulation& sim, uint64_t entity_id);
[[nodiscard]] std::string encode_analytics_json(
    const SimStats& stats,
    float measured_tps,
    bool paused,
    bool turbo,
    uint8_t speed_x10
);
[[nodiscard]] std::string encode_phylogeny_json(const Simulation& sim, uint32_t max_clades = 200U);

} // namespace cc
