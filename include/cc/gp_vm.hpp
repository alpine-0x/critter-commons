#pragma once

#include "cc/morphology.hpp"
#include "cc/types.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace cc {

constexpr uint32_t kMaxGpInstructions = 64;
constexpr uint32_t kMaxVmSteps = 96;

constexpr uint8_t kGpSensorCount = 32;
constexpr uint8_t kGpMemoryCount = 16;
constexpr uint8_t kGpOutputCount = 16;
constexpr uint8_t kGpTotalRegs = kGpSensorCount + kGpMemoryCount + kGpOutputCount; // 64
constexpr uint8_t kGpMemoryBase = kGpSensorCount;                                   // 32
constexpr uint8_t kGpOutputBase = kGpSensorCount + kGpMemoryCount;                  // 48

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

// Named register indices across the 64-register bank.
enum GpReg : uint8_t {
    // Bank 0: Read-Only Sensor Registers [0..31]
    S_ENERGY = 0,
    S_HP = 1,
    S_AGE = 2,
    S_TOXIN = 3,
    S_SUN = 4,
    S_TEMP_DIFF = 5,
    S_NUTRIENT = 6,
    S_PLANT = 7,
    S_DETRITUS = 8,
    S_FLOW_FWD = 9,
    S_FLOW_LAT = 10,
    S_PHERO0 = 11,
    S_PHERO1 = 12,
    S_PHERO2 = 13,
    S_P0_FWD = 14,
    S_P0_LAT = 15,
    S_P1_FWD = 16,
    S_P1_LAT = 17,
    S_P2_FWD = 18,
    S_P2_LAT = 19,
    S_VIS_DIST = 20,
    S_VIS_ANG = 21,
    S_VIS_R = 22,
    S_VIS_G = 23,
    S_VIS_B = 24,
    S_VIS_CLASS = 25,
    S_TOUCH_ROCK = 26,
    S_TOUCH_ENT = 27,
    S_LATCH = 28,
    S_NEIGHBORS = 29,
    S_CLOCK_SIN = 30,
    S_CLOCK_COS = 31,

    // Bank 1: Persistent Memory Registers [32..47]
    M0 = 32, M1 = 33, M2 = 34, M3 = 35,
    M4 = 36, M5 = 37, M6 = 38, M7 = 39,
    M8 = 40, M9 = 41, M10 = 42, M11 = 43,
    M12 = 44, M13 = 45, M14 = 46, M15 = 47,

    // Bank 2: Actuator Output Registers [48..63]
    O_THRUST = 48,
    O_TURN = 49,
    O_INGEST = 50,
    O_LATCH = 51,
    O_VENOM = 52,
    O_PHERO0 = 53,
    O_PHERO1 = 54,
    O_PHERO2 = 55,
    O_COLOR_R = 56,
    O_COLOR_G = 57,
    O_COLOR_B = 58,
    O_GLOW = 59,
    O_DORMANT = 60,
    O_SPORE = 61,
    O_REPRO_ASEX = 62,
    O_REPRO_SEX = 63,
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

// Writable register index normalization (always maps into [32, 63] so sensors are strictly read-only).
[[nodiscard]] constexpr uint8_t gp_normalize_dst(uint8_t dst) noexcept {
    return static_cast<uint8_t>(kGpMemoryBase + (dst & 31U));
}

[[nodiscard]] constexpr uint8_t gp_normalize_src(uint8_t src) noexcept {
    return static_cast<uint8_t>(src & 63U);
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

// Primordial archetype GP bytecode programs matching the 6 morphology archetypes.
[[nodiscard]] GpProgram make_autotroph_program() noexcept;
[[nodiscard]] GpProgram make_grazer_program() noexcept;
[[nodiscard]] GpProgram make_predator_program() noexcept;
[[nodiscard]] GpProgram make_armored_scavenger_program() noexcept;
[[nodiscard]] GpProgram make_parasite_program() noexcept;
[[nodiscard]] GpProgram make_anchored_filter_program() noexcept;
[[nodiscard]] GpProgram make_primordial_seed_program() noexcept;

} // namespace cc
