#pragma once

#include "cc/simulation.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cc {

// Binary WebSocket wire protocol version & message types (little-endian).
constexpr uint8_t kWireProtocolVersion = 3U;

enum class WireMsgType : uint8_t {
    WorldInit = 0x01,
    FrameDelta = 0x02,
    FieldSnapshot = 0x03,
    TerrainPatch = 0x04,
};

// MSG_FRAME_DELTA v3 sim_flags bits.
constexpr uint8_t kFrameFlagPaused = 1U << 0;
constexpr uint8_t kFrameFlagTurbo = 1U << 1;
constexpr uint8_t kFrameFlagKeyframe = 1U << 2;
constexpr uint8_t kFrameFlagTerrainDirty = 1U << 3;
constexpr uint8_t kFrameFlagHasMacro = 1U << 4;

// Tier-2 continental streaming budgets.
constexpr uint32_t kMaxNearStreamEntities = 12288U;
constexpr uint32_t kMaxStreamMicroFauna = 16384U;
constexpr uint32_t kMaxFieldOverlayDim = 256U;

// Bitmask for MSG_FIELD_SNAPSHOT layers.
constexpr uint8_t kFieldLayerPlant = 1U << 0;
constexpr uint8_t kFieldLayerNutrient = 1U << 1;
constexpr uint8_t kFieldLayerDetritus = 1U << 2;
constexpr uint8_t kFieldLayerTemperature = 1U << 3;
constexpr uint8_t kFieldLayerPhero0 = 1U << 4;
constexpr uint8_t kFieldLayerPhero1 = 1U << 5;
constexpr uint8_t kFieldLayerPhero2 = 1U << 6;
constexpr uint8_t kFieldLayerTerrain = 1U << 7; // u16 heightfield + biome + moisture + river_flux + flow

// Compact per-segment wire descriptor for 3D articulated FK (24 bytes on wire).
struct SnapshotSegment {
    int8_t parent_idx = -1;          // Compact parent index in emitted grown segment array (-1 for Core)
    uint8_t organ_type = 0;          // OrganType 0..11
    int8_t side = 0;                 // -1 = right, 0 = centerline, +1 = left
    uint8_t gp_channel = 0;          // 0 = pure CPG, 1 = pitch/hop, 2 = limb action
    uint8_t hp_u8 = 255;             // [0..255]
    uint8_t param = 0;               // Organ-specific param
    uint8_t attach_u_u8 = 128;       // [0..255] -> [0, 1]
    uint8_t length_u8 = 82;          // [0..255] -> [0, 14.0]
    uint8_t rx_u8 = 83;              // [0..255] -> [0, 5.5]
    uint8_t ry_u8 = 83;              // [0..255] -> [0, 5.5]
    uint8_t cpg_freq_u8 = 64;        // [0..255] -> [0, 4.0]
    uint8_t cpg_water_scale_u8 = 102;// [0..255] -> [0, 2.5]
    int16_t attach_yaw_q = 0;        // [-32767..32767] -> [-pi, pi]
    int16_t attach_pitch_q = 0;      // [-32767..32767] -> [-pi, pi]
    int16_t rest_yaw_q = 0;          // [-32767..32767] -> [-pi, pi]
    int16_t rest_pitch_q = 0;        // [-32767..32767] -> [-pi, pi]
    int8_t cpg_amp_pitch_i8 = 0;     // [-127..127] -> [-1.25, 1.25]
    int8_t cpg_amp_yaw_i8 = 0;       // [-127..127] -> [-1.25, 1.25]
    int16_t cpg_phase_q = 0;         // [-32767..32767] -> [-pi, pi]
};

struct SnapshotEntity {
    uint32_t slot = 0;
    uint64_t id = 0;
    uint32_t species_id = 0;
    uint32_t struct_hash = 0;
    uint32_t grown_mask = 0;
    float com_x = 0.0f;
    float com_y = 0.0f;
    float com_z = 0.0f;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float gait_phase = 0.0f;
    int16_t yaw_q = 0;
    int16_t pitch_q = 0;
    int16_t roll_q = 0;
    int8_t gait_drive_i8 = 0;
    int8_t turn_i8 = 0;
    int8_t pitch_jump_i8 = 0;
    int8_t limb_action_i8 = 0;
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t glow = 0;
    uint8_t flags = 0;               // low 4 bits: entity flags, bits 4..5: latch_type
    uint8_t hp_u8 = 255;
    uint8_t bp_count = 1;
    uint8_t grown_count = 1;
    uint8_t bounding_radius_x10 = 40;
    uint8_t pattern_byte = 0;        // Packed skin pattern: bits 0..2 type, 3..4 scale, 5..7 contrast
    uint32_t segment_offset = 0;     // Index into FrameSnapshot::segments
    uint32_t group_id = 0;
    uint8_t social_packed = 0;       // bits 0..1: sex, bits 2..4: role, bit 5: alarmed, bit 6: sparring, bit 7: feeding
    uint8_t dominance_u8 = 0;
    uint16_t group_size = 0;
    uint8_t ingest_u8 = 0;           // [0..255] -> [0, 1] Mouth jaw snapping driver
    uint8_t display_u8 = 0;          // [0..255] -> [0, 1] Crest frill flare driver
    uint8_t vocal_u8 = 0;            // [0..255] -> [0, 1] VocalSac inflation driver
    uint8_t effect_flags = 0;        // bit 0: stunned, bit 1: webbed, bit 2: shocking, bit 3: launching
};

struct SnapshotLatch {
    uint64_t id = 0;
    float ax = 0.0f;
    float ay = 0.0f;
    float az = 0.0f;
    float bx = 0.0f;
    float by = 0.0f;
    float bz = 0.0f;
    uint8_t latch_type = 0;
};

struct SnapshotSocialLink {
    uint64_t src_id = 0;
    float ax = 0.0f;
    float ay = 0.0f;
    float az = 0.0f;
    float bx = 0.0f;
    float by = 0.0f;
    float bz = 0.0f;
    uint8_t link_type = 0;           // SocialLinkType (1=FamilyBond, 2=PackHunt, 3=DominanceSpar, 4=ParentalFeed)
};

// Compact 8-byte wire record for a lightweight micro-fauna swarm individual (Section F).
struct SnapshotMicroFauna {
    uint16_t x_q = 0;                // [0..65535] -> [0, world_width]
    uint16_t y_q = 0;                // [0..65535] -> [0, world_height]
    uint16_t z_q = 0;                // [0..65535] -> [0, max_world_z]
    int8_t yaw_i8 = 0;               // [-127..127] -> [-pi, pi]
    uint8_t guild_phase = 0;         // bits 0..1: MicroGuild (0..2), bits 2..7: phase [0..63]
};

// 36-byte wire record for an active transient world effect (Section G: Web/Ink/Spit/Arc/Ring).
struct SnapshotWorldEffect {
    uint8_t kind = 0;                // WorldEffectKind (0..5)
    uint8_t flags = 0;               // kWorldEffectFlag*
    uint8_t age_frac_u8 = 0;         // [0..255] -> [0, 1] normalized lifetime progress
    uint8_t r = 128;
    uint8_t g = 128;
    uint8_t b = 128;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float bx = 0.0f;                 // Velocity or endpoint bx/by/bz
    float by = 0.0f;
    float bz = 0.0f;
    float radius = 2.0f;
};

// 32-byte wire record for an active interactive WorldObject (Section H: Carcass/Egg/FoodCache).
struct SnapshotWorldObject {
    uint32_t id = 0;                 // Lower 32 bits of WorldObjectPool::id
    uint8_t kind = 0;                // ObjectKind (0=Carcass, 1=Egg, 2=FoodCache)
    uint8_t flags = 0;               // kWorldObjectFlag* (carried/brooded/sheltered)
    uint8_t progress_u8 = 0;         // [0..255]: Egg incubation [0,1], or Carcass/Cache freshness [0,1]
    uint8_t r = 128;
    uint8_t g = 128;
    uint8_t b = 128;
    uint16_t biomass_x100 = 0;       // [0..65535] -> [0, 655.35] biomass
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float radius = 2.0f;
    float aux = 0.0f;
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
    float sea_level_z = 0.0f;
    float world_width = 2048.0f;
    float world_height = 2048.0f;
    float max_z_wire = 320.0f;
    Topology topology = Topology::Bounded;
    uint32_t slot_capacity = 0;

    std::vector<SnapshotEntity> entities;
    std::vector<SnapshotSegment> segments;
    std::vector<SnapshotLatch> latches;
    std::vector<SnapshotSocialLink> social_links;
    std::vector<SnapshotMicroFauna> micro_fauna;
    std::vector<SnapshotWorldEffect> world_effects;
    std::vector<SnapshotWorldObject> world_objects;
};

// Captures an immutable 3D snapshot of all living entities & segment trees for network streaming.
[[nodiscard]] FrameSnapshot capture_frame_snapshot(
    const Simulation& sim,
    uint32_t world_epoch,
    bool paused,
    bool turbo,
    uint8_t speed_x10,
    float measured_tps,
    bool terrain_dirty
);

// Per-client 3D camera & selection AOI state for dual-tier MSG_FRAME_DELTA v3.
struct ClientViewState {
    bool has_view = false;
    float cam_x = 0.0f;
    float cam_y = 0.0f;
    float cam_z = 0.0f;
    float cam_dist = 1500.0f;
    float aoi_radius = 4500.0f;
    uint64_t selected_id = 0;
};

// Flat slot-indexed delta compression entry for MSG_FRAME_DELTA v3 (id == 0 => slot inactive on client).
struct ClientTrackedSlot {
    uint64_t id = 0;
    uint32_t struct_hash = 0;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float gait_phase = 0.0f;
    int16_t yaw_q = 0;
    int16_t pitch_q = 0;
    int16_t roll_q = 0;
    uint32_t act_packed = 0;
    uint32_t rgba_packed = 0;
    uint8_t flags = 0;
    uint8_t hp_u8 = 0;
    uint32_t group_id = 0;
    uint8_t social_packed = 0;
    uint8_t dominance_u8 = 0;
    uint16_t group_size = 0;
    uint32_t act2_packed = 0;
    uint32_t last_seen_seq = 0;
};

class DeltaEncoderState {
public:
    void reset() {
        for (uint32_t s : active_slots_) {
            if (s < slots_.size()) {
                slots_[s].id = 0ULL;
            }
        }
        active_slots_.clear();
        frame_seq_ = 0;
        last_epoch_ = 0;
        last_macro_count_ = 0;
        needs_keyframe_ = true;
    }

    void mark_needs_keyframe() noexcept { needs_keyframe_ = true; }
    [[nodiscard]] bool needs_keyframe() const noexcept { return needs_keyframe_; }

    // Encodes a binary MSG_FRAME_DELTA v3 (dual-tier Near-AOI slot deltas + 12-byte continental macro impostors).
    [[nodiscard]] std::vector<uint8_t> encode_delta(
        const FrameSnapshot& snap,
        bool force_keyframe = false,
        const ClientViewState& view = {}
    );

private:
    std::vector<ClientTrackedSlot> slots_;
    std::vector<uint32_t> active_slots_;
    uint32_t frame_seq_ = 0;
    uint32_t last_epoch_ = 0;
    uint32_t last_macro_count_ = 0;
    bool needs_keyframe_ = true;
};

// Encodes binary MSG_WORLD_INIT v3 (3D world metadata + u16 heightfield + biomes + moisture + rivers + flow).
[[nodiscard]] std::vector<uint8_t> encode_world_init(const Simulation& sim, uint32_t world_epoch);

// Encodes binary MSG_FIELD_SNAPSHOT v3 (adaptive <=256x256 downsampled dynamic overlays + optional full terrain).
[[nodiscard]] std::vector<uint8_t> encode_field_snapshot(const Simulation& sim, uint8_t layer_mask);

// Encodes binary MSG_TERRAIN_PATCH v3 (localized dirty sub-rectangle after live terrain sculpting).
[[nodiscard]] std::vector<uint8_t> encode_terrain_patch(const Simulation& sim, const TerrainDirtyRect& rect);

// Encodes JSON messages for low-frequency structured telemetry & deep 3D/GP debugging.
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
