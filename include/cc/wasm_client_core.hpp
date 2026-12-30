#pragma once

#include "cc/wire_format.hpp"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__wasm32__) || defined(__GNUC__) || defined(__clang__)
#define CC_WASM_EXPORT __attribute__((visibility("default")))
#else
#define CC_WASM_EXPORT
#endif

// Fixed pool & VBO capacities (bytes/elements pre-allocated in cc_wasm_init).
enum : uint32_t {
    kWasmMaxNearEntities = 12288U,
    kWasmMinSlotCap = 131072U,
    kWasmMaxSlotCap = 262144U,
    kWasmMaxMacroEntities = 131072U,
    kWasmMaxMicroEntities = 16384U,
    kWasmMaxLatches = 2048U,
    kWasmMaxSocialLinks = 1024U,
    kWasmMaxWorldObjects = 2048U,
    kWasmMaxWorldEffects = 512U,

    kWasmOrganAtlasMeshCount = 11U,
    kWasmFloraBucketCount = 4U,
    kWasmWorldObjBucketCount = 3U,
    kWasmEffectBucketCount = 2U,

    kWasmMaxOrganInsts = 65536U,
    kWasmMaxMacroInsts = 131072U,
    kWasmMaxShadowInsts = 12288U,
    kWasmMaxMicroInsts = 16384U,
    kWasmMaxFloraInsts = 32768U,
    kWasmMaxWorldObjInsts = 2048U,
    kWasmMaxEffectInsts = 512U,
    kWasmMaxLineVerts = 65536U,

    kWasmTerrainChunkCells = 64U,
    kWasmMaxTerrainChunkVerts = 64U * 64U * 6U, // 24576 non-indexed GL_TRIANGLES verts
    kWasmMaxVisibleChunks = 1024U,
    kWasmMaxHerdLabels = 256U,
};

// Packet ingest return codes.
enum : int32_t {
    kWasmIngestInvalid = 0,
    kWasmIngestWorldInit = 1,
    kWasmIngestFrameDelta = 2,
    kWasmIngestFieldSnapshot = 3,
    kWasmIngestTerrainPatch = 4,
};

// Overlay flags passed to cc_wasm_build_frame().
enum : uint32_t {
    kWasmOverlayBiome = 1U << 0,
    kWasmOverlayNutrient = 1U << 1,
    kWasmOverlayTemp = 1U << 2,
    kWasmOverlayFlow = 1U << 3,
    kWasmOverlayPhero = 1U << 4,
    kWasmOverlayVision = 1U << 5,
    kWasmOverlaySocial = 1U << 6,
    kWasmOverlayAcoustics = 1U << 7,
};

// Texture dirty mask bits in WasmFrameDescriptor::tex_dirty_mask.
enum : uint32_t {
    kWasmTexDirtyEco = 1U << 0,
    kWasmTexDirtyPhero = 1U << 1,
    kWasmTexDirtyHeight = 1U << 2,
};

// Quality mode values passed to cc_wasm_build_frame().
enum : uint32_t {
    kWasmQualityPixel2x = 0U,
    kWasmQualityPixel3x = 1U,
    kWasmQualityCrisp1x = 2U,
};

struct WasmVisibleTerrainChunk {
    uint16_t chunk_x;
    uint16_t chunk_y;
    uint16_t lod;
    uint16_t dirty;
};

struct WasmHerdLabel {
    float x;
    float y;
    float z;
    uint32_t group_id;
    uint32_t group_size;
    uint32_t has_hunter;
};

// Exact descriptor shared with web/js/wasm_bridge.js.
// uint64_t tick is placed first so all 32-bit fields and wasm32 pointers pack with zero hidden gaps.
struct WasmFrameDescriptor {
    uint64_t tick;                                     // +0
    uint32_t frame_seq;                                // +8
    uint32_t world_epoch;                              // +12
    uint32_t alive_count;                              // +16
    uint32_t sim_flags;                                // +20
    uint32_t speed_x10;                                // +24
    float measured_tps;                                // +28
    float sunlight;                                    // +32
    float temp_offset;                                 // +36
    float day_phase;                                   // +40
    float season_phase;                                // +44
    float sea_level_z;                                 // +48
    float world_width;                                 // +52
    float world_height;                                // +56
    float terrain_height_scale;                        // +60
    float max_flow;                                    // +64
    uint32_t grid_width;                               // +68
    uint32_t grid_height;                              // +72
    uint32_t overlay_width;                            // +76
    uint32_t overlay_height;                           // +80
    uint32_t topology;                                 // +84
    uint32_t map_preset;                               // +88
    uint32_t start_origin;                             // +92
    uint32_t tex_dirty_mask;                           // +96 (bits: 1=eco, 2=phero, 4=height)
    uint32_t terrain_chunk_cols;                       // +100
    uint32_t terrain_chunk_rows;                       // +104
    uint32_t visible_chunk_count;                      // +108
    const WasmVisibleTerrainChunk* visible_chunks_ptr; // +112
    const float* terrain_chunk_vert_ptr;               // +116
    const float* organ_inst_ptr;                       // +120
    uint32_t organ_total_count;                        // +124
    uint32_t organ_offsets[11];                        // +128
    uint32_t organ_counts[11];                         // +172
    const float* macro_inst_ptr;                       // +216
    uint32_t macro_count;                              // +220
    const float* shadow_inst_ptr;                      // +224
    uint32_t shadow_count;                             // +228
    const float* micro_inst_ptr;                       // +232
    uint32_t micro_count;                              // +236
    const float* flora_inst_ptr;                       // +240
    uint32_t flora_offsets[4];                         // +244
    uint32_t flora_counts[4];                          // +260
    const float* world_obj_inst_ptr;                   // +276
    uint32_t world_obj_offsets[3];                     // +280
    uint32_t world_obj_counts[3];                      // +292
    const float* effect_inst_ptr;                      // +304
    uint32_t effect_offsets[2];                        // +308
    uint32_t effect_counts[2];                         // +316
    const float* line_vert_ptr;                        // +324
    uint32_t line_vert_count;                          // +328
    const WasmHerdLabel* herd_labels_ptr;              // +332
    uint32_t herd_label_count;                         // +336
    uint32_t biome_target;                             // +340
    uint32_t weather_kind;                             // +344
    uint32_t weather_mode_flags;                       // +348 (bits 0..6 mode, bit 7 enable_weather)
    float weather_intensity;                           // +352
    float cloud_cover;                                 // +356
    float precip_intensity;                            // +360
    float snow_frac;                                   // +364
    float fog_density;                                 // +368
    float lightning_flash;                             // +372
    float wind_vx;                                     // +376
    float wind_vy;                                     // +380
    float front_x;                                     // +384
    float front_y;                                     // +388
    float front_radius;                                // +392
    uint32_t front_kind;                               // +396 (255 = none)
};

#if defined(__wasm32__)
static_assert(sizeof(WasmVisibleTerrainChunk) == 8U, "WasmVisibleTerrainChunk must be 8 bytes");
static_assert(sizeof(WasmHerdLabel) == 24U, "WasmHerdLabel must be 24 bytes");
static_assert(offsetof(WasmFrameDescriptor, tick) == 0U, "tick offset");
static_assert(offsetof(WasmFrameDescriptor, frame_seq) == 8U, "frame_seq offset");
static_assert(offsetof(WasmFrameDescriptor, visible_chunks_ptr) == 112U, "visible_chunks_ptr offset");
static_assert(offsetof(WasmFrameDescriptor, organ_offsets) == 128U, "organ_offsets offset");
static_assert(offsetof(WasmFrameDescriptor, macro_inst_ptr) == 216U, "macro_inst_ptr offset");
static_assert(offsetof(WasmFrameDescriptor, flora_inst_ptr) == 240U, "flora_inst_ptr offset");
static_assert(offsetof(WasmFrameDescriptor, world_obj_inst_ptr) == 276U, "world_obj_inst_ptr offset");
static_assert(offsetof(WasmFrameDescriptor, effect_inst_ptr) == 304U, "effect_inst_ptr offset");
static_assert(offsetof(WasmFrameDescriptor, line_vert_ptr) == 324U, "line_vert_ptr offset");
static_assert(offsetof(WasmFrameDescriptor, herd_labels_ptr) == 332U, "herd_labels_ptr offset");
static_assert(offsetof(WasmFrameDescriptor, herd_label_count) == 336U, "herd_label_count offset");
static_assert(offsetof(WasmFrameDescriptor, biome_target) == 340U, "biome_target offset");
static_assert(offsetof(WasmFrameDescriptor, weather_kind) == 344U, "weather_kind offset");
static_assert(offsetof(WasmFrameDescriptor, cloud_cover) == 356U, "cloud_cover offset");
static_assert(offsetof(WasmFrameDescriptor, wind_vx) == 376U, "wind_vx offset");
static_assert(offsetof(WasmFrameDescriptor, front_kind) == 396U, "front_kind offset");
#endif

CC_WASM_EXPORT int32_t cc_wasm_init(uint32_t max_entities);
CC_WASM_EXPORT uint8_t* cc_wasm_packet_buf_ptr(uint32_t min_cap);
CC_WASM_EXPORT uint8_t* cc_wasm_scratch_ptr(void);
CC_WASM_EXPORT int32_t cc_wasm_ingest_packet(uint32_t byte_len, double now_ms);
CC_WASM_EXPORT int32_t cc_wasm_get_last_error(void);

CC_WASM_EXPORT void cc_wasm_set_brush_state(
    int32_t active,
    float wx,
    float wy,
    float radius,
    uint32_t rgba_packed
);

CC_WASM_EXPORT void cc_wasm_set_vision_state(
    int32_t active,
    float max_range,
    float half_fov,
    float hit_dist,
    float hit_rel_angle,
    float hit_rel_pitch
);

CC_WASM_EXPORT void cc_wasm_build_frame(
    double now_ms,
    const float* view_proj_16,
    const float* cam_eye_3,
    float px_per_unit,
    uint32_t quality_mode,
    uint32_t overlay_flags,
    uint32_t selected_id_lo,
    uint32_t selected_id_hi
);

CC_WASM_EXPORT const WasmFrameDescriptor* cc_wasm_get_frame_desc(void);
CC_WASM_EXPORT int32_t cc_wasm_is_terrain_chunk_dirty(uint32_t chunk_x, uint32_t chunk_y);
CC_WASM_EXPORT uint32_t cc_wasm_build_terrain_chunk_mesh(uint32_t chunk_x, uint32_t chunk_y, uint32_t lod);

CC_WASM_EXPORT const uint8_t* cc_wasm_get_eco_rgba_ptr(uint32_t* out_w, uint32_t* out_h);
CC_WASM_EXPORT const uint8_t* cc_wasm_get_phero_rgba_ptr(uint32_t* out_w, uint32_t* out_h);
CC_WASM_EXPORT const uint8_t* cc_wasm_get_height_rgba_ptr(uint32_t* out_w, uint32_t* out_h);
CC_WASM_EXPORT void cc_wasm_clear_tex_dirty(uint32_t mask);

CC_WASM_EXPORT float cc_wasm_sample_height(float wx, float wy);
CC_WASM_EXPORT int32_t cc_wasm_raycast_terrain(
    float ox,
    float oy,
    float oz,
    float dx,
    float dy,
    float dz,
    float* out_hit_4
);
CC_WASM_EXPORT int32_t cc_wasm_get_entity_pose(
    uint32_t id_lo,
    uint32_t id_hi,
    double now_ms,
    float* out_pose_7
);

#ifdef __cplusplus
} // extern "C"
#endif
