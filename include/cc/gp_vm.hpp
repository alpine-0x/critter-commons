#pragma once

#include "cc/morphology.hpp"
#include "cc/types.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace cc {

constexpr uint32_t kMaxGpInstructions = 64;
constexpr uint32_t kMaxVmSteps = 96;

constexpr uint8_t kGpSensorCount = 44;
constexpr uint8_t kGpMemoryCount = 16;
constexpr uint8_t kGpOutputCount = 20;
constexpr uint8_t kGpTotalRegs = kGpSensorCount + kGpMemoryCount + kGpOutputCount; // 80
constexpr uint8_t kGpMemoryBase = kGpSensorCount;                                   // 44
constexpr uint8_t kGpOutputBase = kGpSensorCount + kGpMemoryCount;                  // 60
constexpr uint8_t kGpWritableCount = kGpMemoryCount + kGpOutputCount;               // 36

constexpr float kGpImmScale = 1.0f / 256.0f;
constexpr float kGpRegClamp = 10000.0f;

// Instruction modifier flags.
constexpr uint8_t kGpFlagUseImmB = 1U << 0; // Use imm * (1/256) as operand B instead of src1
constexpr uint8_t kGpFlagNegA = 1U << 1;    // Negate operand A before operation
constexpr uint8_t kGpFlagNegB = 1U << 2;    // Negate operand B before operation

enum class GpOpcode : uint8_t {
    Nop = 0,
    // Data & constants
    Mov = 1,
    LoadImm = 2,
    // Arithmetic
    Add = 3,
    Sub = 4,
    Mul = 5,
    Div = 6,
    Mod = 7,
    Neg = 8,
    // Math / trig / clamp / abs
    Abs = 9,
    Min = 10,
    Max = 11,
    Clamp = 12,
    Sin = 13,
    Cos = 14,
    Tanh = 15,
    Sqrt = 16,
    // Comparisons (1.0 if true, 0.0 if false)
    CmpLt = 17,
    CmpLe = 18,
    CmpGt = 19,
    CmpEq = 20,
    // Conditional select & bounded branches
    Select = 21,
    JmpIf = 22,
    JmpIfNot = 23,
    Jmp = 24,
    // Bitwise (Q8.8 fixed-point) & signal ops
    BitAnd = 25,
    BitOr = 26,
    BitXor = 27,
    BitNot = 28,
    Step = 29,
    Pulse = 30,
    Count = 31
};

constexpr uint8_t kGpOpcodeCount = static_cast<uint8_t>(GpOpcode::Count);

// Named register indices across the 80-register 3D + social + aerial bank.
enum GpReg : uint8_t {
    // Bank 0: Read-Only 3D, Social & Aerial Sensor Registers [0..43]
    S_ENERGY = 0,
    S_HP = 1,
    S_OXYGEN = 2,         // [0, 1] Respiratory oxygen reserve
    S_HYDRATION = 3,      // [0, 1] Moisture / hydration reserve
    S_TOXIN = 4,
    S_SUN = 5,
    S_TEMP_DIFF = 6,
    S_NUTRIENT = 7,
    S_PLANT = 8,
    S_DETRITUS = 9,
    S_WATER_DEPTH = 10,   // Positive underwater, negative on land (normalized)
    S_SLOPE_FWD = 11,     // Terrain slope ahead along forward heading
    S_PITCH = 12,         // Current torso pitch angle (rad)
    S_LIMB_CONTACT = 13,  // [0, 1] Fraction of grown limbs in ground/substrate contact
    S_FLOW_FWD = 14,
    S_FLOW_LAT = 15,
    S_PHERO0 = 16,
    S_PHERO1 = 17,
    S_PHERO2 = 18,
    S_P0_LAT = 19,
    S_P1_LAT = 20,
    S_VIS_DIST = 21,
    S_VIS_ANG = 22,       // Horizontal yaw angle to seen target [-pi, pi]
    S_VIS_PITCH = 23,     // Vertical pitch angle to seen target [-pi/2, pi/2]
    S_VIS_R = 24,
    S_VIS_G = 25,
    S_VIS_B = 26,
    S_VIS_CLASS = 27,
    S_TOUCH_ENT = 28,
    S_LATCH = 29,
    S_CLOCK_SIN = 30,
    S_CLOCK_COS = 31,
    S_SOCIAL_ANG = 32,    // Relative yaw [-1, 1] toward herd/pack center, Alpha, or family parent
    S_SOCIAL_DIST = 33,   // Normalized distance [0, 1] to social anchor
    S_KIN_DENSITY = 34,   // Normalized count [0, 1] of nearby groupmates & family kin
    S_VIS_REL = 35,       // Social relation of visually targeted creature (0..4)
    S_DOM_DIFF = 36,      // tanh((rival_or_alpha_dom - self_dom) * 0.25) in [-1, 1]
    S_PACK_TGT_ANG = 37,  // Relative yaw [-1, 1] to active pack hunt target (0 if none)
    S_ALARM = 38,         // Local propagated herd/family alarm intensity [0, 1]
    S_SOCIAL_ROLE = 39,   // Current role scaled [0..4] (Solitary..Alpha)
    S_ALTITUDE = 40,      // Normalized height above max(terrain_z, sea_level_z) [0, 1]
    S_UPDRAFT = 41,       // Local thermal/orographic updraft strength [-0.25, 1.5]
    S_MICRO_DIST = 42,    // Normalized distance [0, 1] to nearest edible micro-fauna (1.0 if none)
    S_MICRO_ANG = 43,     // Relative yaw [-1, 1] toward nearest edible micro-fauna

    // Bank 1: Persistent Memory Registers [44..59]
    M0 = 44, M1 = 45, M2 = 46, M3 = 47,
    M4 = 48, M5 = 49, M6 = 50, M7 = 51,
    M8 = 52, M9 = 53, M10 = 54, M11 = 55,
    M12 = 56, M13 = 57, M14 = 58, M15 = 59,

    // Bank 2: 3D & Social Actuator Output Registers [60..79]
    O_GAIT_DRIVE = 60,    // [-1, 1] Primary locomotion / CPG gait drive
    O_TURN = 61,          // [-1, 1] Differential steering & rudder yaw
    O_PITCH_JUMP = 62,    // [-1, 1] Dive/climb pitch or terrestrial hop/pounce (gp_channel 1)
    O_LIMB_ACTION = 63,   // [-1, 1] Active strike / jaw / pincer actuation (gp_channel 2)
    O_INGEST = 64,
    O_LATCH = 65,
    O_VENOM = 66,
    O_PHERO0 = 67,
    O_PHERO1 = 68,
    O_PHERO2 = 69,
    O_COLOR_RGB = 70,     // [-1, 1] Active chromatic shift (warm aposematic <-> cool cryptic)
    O_GLOW = 71,
    O_DORMANT = 72,
    O_SPORE = 73,
    O_REPRO_ASEX = 74,
    O_REPRO_SEX = 75,
    O_SOCIAL_COHESION = 76, // [-1, 1] Flocking/following drive
    O_SOCIAL_SIGNAL = 77,   // [-1, 1] Rally/alarm/display (> 0.5) or appease/yield (< -0.5)
    O_SHARE_CARE = 78,      // [0, 1] Active parental provisioning & juvenile protection
    O_DOMINANCE = 79,       // [0, 1] Rival dominance challenge / Alpha stand-ground drive
};

// Fixed-width 8-byte packed bytecode instruction (zero heap allocation, cache-friendly).
struct GpInstruction {
    uint8_t opcode = 0;
    uint8_t dst = kGpMemoryBase;
    uint8_t src0 = 0;
    uint8_t src1 = 0;
    uint8_t src2 = 0;
    uint8_t flags = 0;
    int16_t imm = 0;

    constexpr bool operator==(const GpInstruction&) const noexcept = default;
};

static_assert(sizeof(GpInstruction) == 8, "GpInstruction must be exactly 8 bytes packed");

struct GpProgram {
    std::array<GpInstruction, kMaxGpInstructions> code{};
    uint8_t length = 0;

    constexpr bool operator==(const GpProgram& o) const noexcept {
        if (length != o.length) {
            return false;
        }
        const uint32_t n = length <= kMaxGpInstructions ? length : kMaxGpInstructions;
        for (uint32_t i = 0; i < n; ++i) {
            if (!(code[i] == o.code[i])) {
                return false;
            }
        }
        return true;
    }
};

struct GpVmDebugState {
    std::array<float, kGpTotalRegs> regs{};
    uint32_t steps_executed = 0;
    uint32_t end_pc = 0;
};

// Fixed-point immediate helper: encodes float value into Q8.8 int16_t.
[[nodiscard]] constexpr int16_t gp_encode_imm(float v) noexcept {
    if (!(v == v)) {
        return 0; // Guard against NaN (constexpr-safe)
    }
    const float scaled = v * 256.0f;
    if (scaled >= 32767.0f) {
        return 32767;
    }
    if (scaled <= -32768.0f) {
        return -32768;
    }
    return static_cast<int16_t>(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
}

[[nodiscard]] constexpr float gp_decode_imm(int16_t imm) noexcept {
    return static_cast<float>(imm) * kGpImmScale;
}

// Writable register index normalization (always maps into [44, 79] so sensors are strictly read-only).
[[nodiscard]] constexpr uint8_t gp_normalize_dst(uint8_t dst) noexcept {
    if (dst >= kGpMemoryBase && dst < kGpTotalRegs) {
        return dst;
    }
    return static_cast<uint8_t>(kGpMemoryBase + (dst % kGpWritableCount));
}

[[nodiscard]] constexpr uint8_t gp_normalize_src(uint8_t src) noexcept {
    return static_cast<uint8_t>(src % kGpTotalRegs);
}

// Compact instruction constructors for primordial programs and tests.
[[nodiscard]] constexpr GpInstruction gp_inst_imm(uint8_t dst, float val) noexcept {
    return GpInstruction{
        static_cast<uint8_t>(GpOpcode::LoadImm),
        gp_normalize_dst(dst),
        0, 0, 0, 0,
        gp_encode_imm(val)
    };
}

[[nodiscard]] constexpr GpInstruction gp_inst_unary(
    GpOpcode op, uint8_t dst, uint8_t src0, uint8_t flags = 0
) noexcept {
    return GpInstruction{
        static_cast<uint8_t>(op),
        gp_normalize_dst(dst),
        gp_normalize_src(src0),
        0, 0,
        static_cast<uint8_t>(flags & (kGpFlagNegA | kGpFlagNegB | kGpFlagUseImmB)),
        0
    };
}

[[nodiscard]] constexpr GpInstruction gp_inst_binary(
    GpOpcode op, uint8_t dst, uint8_t src0, uint8_t src1, uint8_t flags = 0
) noexcept {
    return GpInstruction{
        static_cast<uint8_t>(op),
        gp_normalize_dst(dst),
        gp_normalize_src(src0),
        gp_normalize_src(src1),
        0,
        static_cast<uint8_t>(flags & (kGpFlagNegA | kGpFlagNegB)),
        0
    };
}

[[nodiscard]] constexpr GpInstruction gp_inst_binary_imm(
    GpOpcode op, uint8_t dst, uint8_t src0, float imm_b, uint8_t flags = 0
) noexcept {
    return GpInstruction{
        static_cast<uint8_t>(op),
        gp_normalize_dst(dst),
        gp_normalize_src(src0),
        0, 0,
        static_cast<uint8_t>((flags & (kGpFlagNegA | kGpFlagNegB)) | kGpFlagUseImmB),
        gp_encode_imm(imm_b)
    };
}

[[nodiscard]] constexpr GpInstruction gp_inst_ternary(
    GpOpcode op, uint8_t dst, uint8_t src0, uint8_t src1, uint8_t src2, uint8_t flags = 0
) noexcept {
    return GpInstruction{
        static_cast<uint8_t>(op),
        gp_normalize_dst(dst),
        gp_normalize_src(src0),
        gp_normalize_src(src1),
        gp_normalize_src(src2),
        static_cast<uint8_t>(flags & (kGpFlagNegA | kGpFlagNegB)),
        0
    };
}

[[nodiscard]] constexpr GpInstruction gp_inst_branch(
    GpOpcode op, uint8_t cond_reg, int16_t rel_offset, uint8_t flags = 0
) noexcept {
    return GpInstruction{
        static_cast<uint8_t>(op),
        kGpMemoryBase,
        gp_normalize_src(cond_reg),
        0, 0,
        static_cast<uint8_t>(flags & kGpFlagNegA),
        rel_offset
    };
}

// Sanitizes a program in-place so all opcodes, registers, flags, and length are valid.
void sanitize_program(GpProgram& prog) noexcept;

// Executes a Linear GP program with zero heap allocations and a strict step budget.
// Updates persistent `memory` registers in-place and writes outputs to `out_outputs`.
// Optionally populates `debug_out` with the full 64-register snapshot and step count.
uint32_t execute_gp_program(
    const GpProgram& prog,
    const std::array<float, kGpSensorCount>& sensors,
    std::array<float, kGpMemoryCount>& memory,
    std::array<float, kGpOutputCount>& out_outputs,
    GpVmDebugState* debug_out = nullptr,
    uint32_t max_steps = kMaxVmSteps
) noexcept;

// Translates the 16 VM output registers into a clamped ActuatorState.
[[nodiscard]] ActuatorState actuators_from_gp_outputs(
    const std::array<float, kGpOutputCount>& outputs
) noexcept;

// Disassembler & naming utilities for browser debugger & CLI inspection.
[[nodiscard]] const char* gp_opcode_name(GpOpcode op) noexcept;
[[nodiscard]] const char* gp_register_name(uint8_t reg) noexcept;
[[nodiscard]] std::string disassemble_instruction(const GpInstruction& inst, uint32_t pc);
[[nodiscard]] std::string disassemble_program(const GpProgram& prog);

// Deterministic hash of a GP program.
void hash_program(const GpProgram& prog, StateHasher& hasher) noexcept;

// Primordial GP bytecode programs for all 14 multi-habitat 3D archetypes + aquatic-origin seed.
[[nodiscard]] GpProgram make_aquatic_grazer_program() noexcept;
[[nodiscard]] GpProgram make_aquatic_hunter_program() noexcept;
[[nodiscard]] GpProgram make_kelp_autotroph_program() noexcept;
[[nodiscard]] GpProgram make_amphibious_crawler_program() noexcept;
[[nodiscard]] GpProgram make_coastal_parasite_program() noexcept;
[[nodiscard]] GpProgram make_quadruped_grazer_program() noexcept;
[[nodiscard]] GpProgram make_raptorial_predator_program() noexcept;
[[nodiscard]] GpProgram make_armored_scavenger_program() noexcept;
[[nodiscard]] GpProgram make_sky_glider_program() noexcept;
[[nodiscard]] GpProgram make_aerial_raptor_program() noexcept;
[[nodiscard]] GpProgram make_hover_insect_program() noexcept;
[[nodiscard]] GpProgram make_abyssal_serpent_program() noexcept;
[[nodiscard]] GpProgram make_saltatorial_hopper_program() noexcept;
[[nodiscard]] GpProgram make_canopy_flora_program() noexcept;
[[nodiscard]] GpProgram make_aquatic_origin_seed_program() noexcept;
[[nodiscard]] GpProgram make_archetype_program(uint32_t archetype_idx) noexcept;

// Legacy archetype program aliases for Milestone 7/8 transition.
[[nodiscard]] inline GpProgram make_autotroph_program() noexcept { return make_kelp_autotroph_program(); }
[[nodiscard]] inline GpProgram make_grazer_program() noexcept { return make_aquatic_grazer_program(); }
[[nodiscard]] inline GpProgram make_predator_program() noexcept { return make_aquatic_hunter_program(); }
[[nodiscard]] inline GpProgram make_parasite_program() noexcept { return make_coastal_parasite_program(); }
[[nodiscard]] inline GpProgram make_anchored_filter_program() noexcept { return make_kelp_autotroph_program(); }
[[nodiscard]] inline GpProgram make_primordial_seed_program() noexcept { return make_aquatic_origin_seed_program(); }

} // namespace cc
