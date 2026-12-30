#pragma once

#include <stdint.h>

namespace cc {
inline namespace wire_format {

// Binary WebSocket wire protocol version & message types (little-endian).
constexpr uint8_t kWireProtocolVersion = 4U;

enum class WireMsgType : uint8_t {
    WorldInit = 0x01,
    FrameDelta = 0x02,
    FieldSnapshot = 0x03,
    TerrainPatch = 0x04,
};

// MSG_FRAME_DELTA v4 sim_flags bits (byte [2]).
constexpr uint8_t kFrameFlagPaused = 1U << 0;
constexpr uint8_t kFrameFlagTurbo = 1U << 1;
constexpr uint8_t kFrameFlagKeyframe = 1U << 2;
constexpr uint8_t kFrameFlagTerrainDirty = 1U << 3;
constexpr uint8_t kFrameFlagHasMacro = 1U << 4;

// Tier-2 continental streaming budgets & overlay limits.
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

// Wire quantization bounds shared by backend encoder and WASM client core decoder.
constexpr float kWireSegLenMax = 14.0f;
constexpr float kWireSegRadMax = 5.5f;
constexpr float kWireCpgFreqMax = 4.0f;
constexpr float kWireCpgWaterScaleMax = 2.5f;
constexpr float kWireCpgAmpMax = 1.25f;

// Exact v4 wire header & record sizes (bytes).
constexpr uint32_t kWireWorldInitHdrBytes = 104U;
constexpr uint32_t kWireFrameDeltaHdrBytes = 76U;
constexpr uint32_t kWireStructEntHdrBytes = 32U;
constexpr uint32_t kWireSegBytes = 24U;
constexpr uint32_t kWireNearKinBytes = 40U;
constexpr uint32_t kWireMacroBytes = 8U;
constexpr uint32_t kWireLatchBytes = 33U;
constexpr uint32_t kWireSocialLinkBytes = 33U;
constexpr uint32_t kWireMicroFaunaBytes = 8U;
constexpr uint32_t kWireWorldEffectBytes = 36U;
constexpr uint32_t kWireWorldObjectBytes = 32U;
constexpr uint32_t kWireFieldSnapshotHdrBytes = 20U;
constexpr uint32_t kWireTerrainPatchHdrBytes = 24U;

// Shared 3D CPG Forward Kinematics & morphology constants (must match src/morphology.cpp).
constexpr uint32_t kWireMaxBodySegments = 24U;
constexpr float kWireCpgTurnScale = 0.85f;
constexpr float kWireCpgRudderScale = 0.35f;
constexpr float kWireCpgLiftTurnScale = 0.70f;
constexpr float kWireGpChannel1PitchScale = 0.65f;
constexpr float kWireGpChannel2PitchScale = 0.55f;
constexpr float kWireGpChannel2YawScale = 0.45f;
constexpr float kWireJointPitchMin = -1.45f;
constexpr float kWireJointPitchMax = 1.45f;
constexpr float kWireJointYawMin = -1.80f;
constexpr float kWireJointYawMax = 1.80f;

} // namespace wire_format
} // namespace cc
