#include "cc/gp_vm.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace cc {

namespace {

[[nodiscard]] inline float sanitize_reg(float v) noexcept {
    if (!std::isfinite(v)) {
        return 0.0f;
    }
    if (v == 0.0f) {
        return 0.0f;
    }
    return std::clamp(v, -kGpRegClamp, kGpRegClamp);
}

[[nodiscard]] inline float clamp_finite(float v, float lo, float hi) noexcept {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : 0.0f;
}

[[nodiscard]] inline uint16_t float_to_q8(float v) noexcept {
    const float clamped = std::clamp(std::isfinite(v) ? v : 0.0f, -128.0f, 127.99609375f);
    const int32_t iv = static_cast<int32_t>(std::floor(clamped * 256.0f + 0.5f));
    const int16_t s16 = static_cast<int16_t>(std::clamp(iv, -32768, 32767));
    return static_cast<uint16_t>(s16);
}

[[nodiscard]] inline float q8_to_float(uint16_t bits) noexcept {
    const int16_t s16 = static_cast<int16_t>(bits);
    return static_cast<float>(s16) * kGpImmScale;
}

struct ProgBuilder {
    GpProgram p{};

    void emit(const GpInstruction& inst) noexcept {
        if (p.length < kMaxGpInstructions) {
            p.code[p.length++] = inst;
        }
    }
};

constexpr std::array<const char*, kGpOpcodeCount> kOpcodeNames = {{
    "NOP",
    "MOV",
    "LOAD",
    "ADD",
    "SUB",
    "MUL",
    "DIV",
    "MOD",
    "NEG",
    "ABS",
    "MIN",
    "MAX",
    "CLAMP",
    "SIN",
    "COS",
    "TANH",
    "SQRT",
    "LT",
    "LE",
    "GT",
    "EQ",
    "SELECT",
    "JMP_IF",
    "JMP_IF_NOT",
    "JMP",
    "BIT_AND",
    "BIT_OR",
    "BIT_XOR",
    "BIT_NOT",
    "STEP",
    "PULSE",
}};

constexpr std::array<const char*, kGpTotalRegs> kRegNames = {{
    // Sensors [0..31]
    "S_ENERGY", "S_HP", "S_AGE", "S_TOXIN",
    "S_SUN", "S_TEMP_DIFF", "S_NUTRIENT", "S_PLANT",
    "S_DETRITUS", "S_FLOW_FWD", "S_FLOW_LAT", "S_PHERO0",
    "S_PHERO1", "S_PHERO2", "S_P0_FWD", "S_P0_LAT",
    "S_P1_FWD", "S_P1_LAT", "S_P2_FWD", "S_P2_LAT",
    "S_VIS_DIST", "S_VIS_ANG", "S_VIS_R", "S_VIS_G",
    "S_VIS_B", "S_VIS_CLASS", "S_TOUCH_ROCK", "S_TOUCH_ENT",
    "S_LATCH", "S_NEIGHBORS", "S_CLOCK_SIN", "S_CLOCK_COS",
    // Memory [32..47]
    "M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "M8", "M9", "M10", "M11", "M12", "M13", "M14", "M15",
    // Outputs [48..63]
    "O_THRUST", "O_TURN", "O_INGEST", "O_LATCH",
    "O_VENOM", "O_PHERO0", "O_PHERO1", "O_PHERO2",
    "O_COLOR_R", "O_COLOR_G", "O_COLOR_B", "O_GLOW",
    "O_DORMANT", "O_SPORE", "O_REPRO_ASEX", "O_REPRO_SEX",
}};

} // namespace

const char* gp_opcode_name(GpOpcode op) noexcept {
    const uint8_t idx = static_cast<uint8_t>(op);
    return idx < kGpOpcodeCount ? kOpcodeNames[idx] : "NOP";
}

const char* gp_register_name(uint8_t reg) noexcept {
    return reg < kGpTotalRegs ? kRegNames[reg] : "S_ENERGY";
}

void sanitize_program(GpProgram& prog) noexcept {
    if (prog.length > kMaxGpInstructions) {
        prog.length = static_cast<uint8_t>(kMaxGpInstructions);
    }
    for (uint32_t i = 0; i < prog.length; ++i) {
        GpInstruction& inst = prog.code[i];
        if (inst.opcode >= kGpOpcodeCount) {
            inst.opcode = static_cast<uint8_t>(inst.opcode % kGpOpcodeCount);
        }
        inst.dst = gp_normalize_dst(inst.dst);
        inst.src0 = gp_normalize_src(inst.src0);
        inst.src1 = gp_normalize_src(inst.src1);
        inst.src2 = gp_normalize_src(inst.src2);
        inst.flags = static_cast<uint8_t>(inst.flags & (kGpFlagUseImmB | kGpFlagNegA | kGpFlagNegB));
    }
    for (uint32_t i = prog.length; i < kMaxGpInstructions; ++i) {
        prog.code[i] = GpInstruction{};
    }
}

uint32_t execute_gp_program(
    const GpProgram& prog,
    const std::array<float, kGpSensorCount>& sensors,
    std::array<float, kGpMemoryCount>& memory,
    std::array<float, kGpOutputCount>& out_outputs,
    GpVmDebugState* debug_out,
    uint32_t max_steps
) noexcept {
    std::array<float, kGpTotalRegs> regs{};

    for (uint32_t i = 0; i < kGpSensorCount; ++i) {
        regs[i] = sanitize_reg(sensors[i]);
    }
    for (uint32_t i = 0; i < kGpMemoryCount; ++i) {
        regs[kGpMemoryBase + i] = sanitize_reg(memory[i]);
    }
    // Output bank starts zeroed each tick.
    for (uint32_t i = 0; i < kGpOutputCount; ++i) {
        regs[kGpOutputBase + i] = 0.0f;
    }

    const int32_t len = static_cast<int32_t>(std::min<uint32_t>(prog.length, kMaxGpInstructions));
    const uint32_t step_limit = std::min<uint32_t>(max_steps, kMaxVmSteps);
    int32_t pc = 0;
    uint32_t steps = 0;

    while (pc >= 0 && pc < len && steps < step_limit) {
        ++steps;
        const GpInstruction& inst = prog.code[static_cast<size_t>(pc)];
        const GpOpcode op = (inst.opcode < kGpOpcodeCount)
            ? static_cast<GpOpcode>(inst.opcode)
            : GpOpcode::Nop;

        const uint8_t dst = gp_normalize_dst(inst.dst);
        float a = regs[gp_normalize_src(inst.src0)];
        if ((inst.flags & kGpFlagNegA) != 0U) {
            a = -a;
        }
        float b = ((inst.flags & kGpFlagUseImmB) != 0U)
            ? gp_decode_imm(inst.imm)
            : regs[gp_normalize_src(inst.src1)];
        if ((inst.flags & kGpFlagNegB) != 0U) {
            b = -b;
        }
        const float c = regs[gp_normalize_src(inst.src2)];

        float res = 0.0f;
        bool write_dst = true;
        int32_t next_pc = pc + 1;

        switch (op) {
            case GpOpcode::Nop:
                write_dst = false;
                break;
            case GpOpcode::Mov:
                res = a;
                break;
            case GpOpcode::LoadImm:
                res = gp_decode_imm(inst.imm);
                break;
            case GpOpcode::Add:
                res = a + b;
                break;
            case GpOpcode::Sub:
                res = a - b;
                break;
            case GpOpcode::Mul:
                res = a * b;
                break;
            case GpOpcode::Div:
                res = (std::abs(b) > 1e-5f) ? (a / b) : 0.0f;
                break;
            case GpOpcode::Mod:
                res = (std::abs(b) > 1e-5f) ? std::fmod(a, b) : 0.0f;
                break;
            case GpOpcode::Neg:
                res = -a;
                break;
            case GpOpcode::Abs:
                res = std::abs(a);
                break;
            case GpOpcode::Min:
                res = std::min(a, b);
                break;
            case GpOpcode::Max:
                res = std::max(a, b);
                break;
            case GpOpcode::Clamp: {
                const float lo = std::min(b, c);
                const float hi = std::max(b, c);
                res = std::clamp(a, lo, hi);
                break;
            }
            case GpOpcode::Sin:
                res = std::sin(a);
                break;
            case GpOpcode::Cos:
                res = std::cos(a);
                break;
            case GpOpcode::Tanh:
                res = std::tanh(a);
                break;
            case GpOpcode::Sqrt:
                res = std::sqrt(std::abs(a));
                break;
            case GpOpcode::CmpLt:
                res = (a < b) ? 1.0f : 0.0f;
                break;
            case GpOpcode::CmpLe:
                res = (a <= b) ? 1.0f : 0.0f;
                break;
            case GpOpcode::CmpGt:
                res = (a > b) ? 1.0f : 0.0f;
                break;
            case GpOpcode::CmpEq:
                res = (std::abs(a - b) <= 1e-3f) ? 1.0f : 0.0f;
                break;
            case GpOpcode::Select:
                res = (a > 0.0f) ? b : c;
                break;
            case GpOpcode::JmpIf:
                write_dst = false;
                if (a > 0.0f) {
                    const int32_t off = (inst.imm == 0) ? 1 : static_cast<int32_t>(inst.imm);
                    next_pc = pc + off;
                }
                break;
            case GpOpcode::JmpIfNot:
                write_dst = false;
                if (a <= 0.0f) {
                    const int32_t off = (inst.imm == 0) ? 1 : static_cast<int32_t>(inst.imm);
                    next_pc = pc + off;
                }
                break;
            case GpOpcode::Jmp: {
                write_dst = false;
                const int32_t off = (inst.imm == 0) ? 1 : static_cast<int32_t>(inst.imm);
                next_pc = pc + off;
                break;
            }
            case GpOpcode::BitAnd:
                res = q8_to_float(static_cast<uint16_t>(float_to_q8(a) & float_to_q8(b)));
                break;
            case GpOpcode::BitOr:
                res = q8_to_float(static_cast<uint16_t>(float_to_q8(a) | float_to_q8(b)));
                break;
            case GpOpcode::BitXor:
                res = q8_to_float(static_cast<uint16_t>(float_to_q8(a) ^ float_to_q8(b)));
                break;
            case GpOpcode::BitNot:
                res = q8_to_float(static_cast<uint16_t>(~float_to_q8(a)));
                break;
            case GpOpcode::Step:
                res = (a >= b) ? 1.0f : -1.0f;
                break;
            case GpOpcode::Pulse:
                res = (a > 0.0f && b <= 0.0f) ? 1.0f : 0.0f;
                break;
            case GpOpcode::Count:
                write_dst = false;
                break;
        }

        if (write_dst) {
            regs[dst] = sanitize_reg(res);
        }
        pc = next_pc;
    }

    for (uint32_t i = 0; i < kGpMemoryCount; ++i) {
        memory[i] = regs[kGpMemoryBase + i];
    }
    for (uint32_t i = 0; i < kGpOutputCount; ++i) {
        out_outputs[i] = regs[kGpOutputBase + i];
    }
    if (debug_out != nullptr) {
        debug_out->regs = regs;
        debug_out->steps_executed = steps;
        debug_out->end_pc = pc < 0 ? 0U : static_cast<uint32_t>(pc);
    }
    return steps;
}

ActuatorState actuators_from_gp_outputs(
    const std::array<float, kGpOutputCount>& outputs
) noexcept {
    ActuatorState act{};
    act.thrust = clamp_finite(outputs[0], -1.0f, 1.0f);
    act.turn = clamp_finite(outputs[1], -1.0f, 1.0f);
    act.ingest = clamp_finite(outputs[2], 0.0f, 1.0f);
    act.latch = clamp_finite(outputs[3], 0.0f, 1.0f);
    act.venom = clamp_finite(outputs[4], 0.0f, 1.0f);
    act.pheromone_emit[0] = clamp_finite(outputs[5], 0.0f, 1.0f);
    act.pheromone_emit[1] = clamp_finite(outputs[6], 0.0f, 1.0f);
    act.pheromone_emit[2] = clamp_finite(outputs[7], 0.0f, 1.0f);
    act.color_shift_r = clamp_finite(outputs[8], -1.0f, 1.0f);
    act.color_shift_g = clamp_finite(outputs[9], -1.0f, 1.0f);
    act.color_shift_b = clamp_finite(outputs[10], -1.0f, 1.0f);
    act.color_glow = clamp_finite(outputs[11], 0.0f, 1.0f);
    act.want_dormant = std::isfinite(outputs[12]) && outputs[12] > 0.5f;
    act.want_spore = std::isfinite(outputs[13]) && outputs[13] > 0.5f;
    act.want_reproduce_asexual = std::isfinite(outputs[14]) && outputs[14] > 0.5f;
    act.want_reproduce_sexual = std::isfinite(outputs[15]) && outputs[15] > 0.5f;
    return act;
}

std::string disassemble_instruction(const GpInstruction& inst, uint32_t pc) {
    std::ostringstream oss;
    oss << std::setw(2) << std::setfill('0') << pc << ": ";

    const GpOpcode op = (inst.opcode < kGpOpcodeCount)
        ? static_cast<GpOpcode>(inst.opcode)
        : GpOpcode::Nop;
    const char* dst_s = gp_register_name(gp_normalize_dst(inst.dst));

    auto fmt_a = [&]() {
        std::string s;
        if ((inst.flags & kGpFlagNegA) != 0U) {
            s += "-";
        }
        s += gp_register_name(gp_normalize_src(inst.src0));
        return s;
    };

    auto fmt_b = [&]() {
        std::ostringstream bs;
        if ((inst.flags & kGpFlagNegB) != 0U) {
            bs << "-";
        }
        if ((inst.flags & kGpFlagUseImmB) != 0U) {
            bs << std::fixed << std::setprecision(3) << gp_decode_imm(inst.imm);
        } else {
            bs << gp_register_name(gp_normalize_src(inst.src1));
        }
        return bs.str();
    };

    auto fmt_c = [&]() {
        return std::string(gp_register_name(gp_normalize_src(inst.src2)));
    };

    switch (op) {
        case GpOpcode::Nop:
            oss << "NOP";
            break;
        case GpOpcode::LoadImm:
            oss << dst_s << " = " << std::fixed << std::setprecision(3) << gp_decode_imm(inst.imm);
            break;
        case GpOpcode::Mov:
            oss << dst_s << " = " << fmt_a();
            break;
        case GpOpcode::Neg:
        case GpOpcode::Abs:
        case GpOpcode::Sin:
        case GpOpcode::Cos:
        case GpOpcode::Tanh:
        case GpOpcode::Sqrt:
        case GpOpcode::BitNot:
            oss << dst_s << " = " << gp_opcode_name(op) << "(" << fmt_a() << ")";
            break;
        case GpOpcode::Clamp:
        case GpOpcode::Select:
            oss << dst_s << " = " << gp_opcode_name(op) << "(" << fmt_a() << ", " << fmt_b() << ", " << fmt_c() << ")";
            break;
        case GpOpcode::JmpIf: {
            const int32_t off = (inst.imm == 0) ? 1 : static_cast<int32_t>(inst.imm);
            const int32_t target = static_cast<int32_t>(pc) + off;
            oss << "if (" << fmt_a() << " > 0) goto " << target;
            break;
        }
        case GpOpcode::JmpIfNot: {
            const int32_t off = (inst.imm == 0) ? 1 : static_cast<int32_t>(inst.imm);
            const int32_t target = static_cast<int32_t>(pc) + off;
            oss << "if (" << fmt_a() << " <= 0) goto " << target;
            break;
        }
        case GpOpcode::Jmp: {
            const int32_t off = (inst.imm == 0) ? 1 : static_cast<int32_t>(inst.imm);
            const int32_t target = static_cast<int32_t>(pc) + off;
            oss << "goto " << target;
            break;
        }
        default:
            oss << dst_s << " = " << gp_opcode_name(op) << "(" << fmt_a() << ", " << fmt_b() << ")";
            break;
    }

    return oss.str();
}

std::string disassemble_program(const GpProgram& prog) {
    std::ostringstream oss;
    const uint32_t n = std::min<uint32_t>(prog.length, kMaxGpInstructions);
    for (uint32_t pc = 0; pc < n; ++pc) {
        if (pc > 0U) {
            oss << "\n";
        }
        oss << disassemble_instruction(prog.code[pc], pc);
    }
    return oss.str();
}

void hash_program(const GpProgram& prog, StateHasher& hasher) noexcept {
    const uint8_t n = prog.length <= kMaxGpInstructions ? prog.length : static_cast<uint8_t>(kMaxGpInstructions);
    hasher.mix_u8(n);
    for (uint32_t i = 0; i < n; ++i) {
        const GpInstruction& inst = prog.code[i];
        hasher.mix_u8(inst.opcode);
        hasher.mix_u8(inst.dst);
        hasher.mix_u8(inst.src0);
        hasher.mix_u8(inst.src1);
        hasher.mix_u8(inst.src2);
        hasher.mix_u8(inst.flags);
        hasher.mix_u32(static_cast<uint32_t>(static_cast<uint16_t>(inst.imm)));
    }
}

// ============================================================================
// Primordial Archetype GP Bytecode Programs
// ============================================================================

GpProgram make_autotroph_program() noexcept {
    ProgBuilder b;
    // Dormancy when dark and low energy: M0 = (S_SUN < 0.08) * (S_ENERGY < 0.18)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M0, S_SUN, 0.08f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_ENERGY, 0.18f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DORMANT, M0, M1));
    // Launch spores when energy > 0.72
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SPORE, S_ENERGY, 0.72f));
    // Also ready to reproduce asexually or sexually when energy is very high
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.84f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.62f));
    sanitize_program(b.p);
    return b.p;
}

GpProgram make_grazer_program() noexcept {
    ProgBuilder b;
    // Always ingest when active
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    // Dormancy if energy < 0.14 and plant < 0.05
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M0, S_ENERGY, 0.14f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_PLANT, 0.05f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DORMANT, M0, M1));
    // Slow down to graze rich plant patches: O_THRUST = SELECT(S_PLANT > 0.25, 0.35, 0.85)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M2, S_PLANT, 0.25f));
    b.emit(gp_inst_imm(M3, 0.35f));
    b.emit(gp_inst_imm(M4, 0.85f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_THRUST, M2, M3, M4));
    // Steering: follow pheromone-0 lateral gradient + gentle biological clock patrol
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M5, S_P0_LAT, 3.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M6, S_CLOCK_SIN, 0.25f));
    b.emit(gp_inst_binary(GpOpcode::Add, M5, M5, M6));
    // Rock avoidance: if touching/facing rock, turn strongly (oscillating sign stored in M7)
    b.emit(gp_inst_imm(M7, 0.95f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, S_TOUCH_ROCK, M7, M5));
    // Emit food trail pheromone 0 when on rich plants
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PHERO0, M2, 0.50f));
    // Reproduction triggers (sexual at lower energy, asexual at higher energy)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.58f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.78f));
    sanitize_program(b.p);
    return b.p;
}

GpProgram make_predator_program() noexcept {
    ProgBuilder b;
    // Always ready to bite/eat and inject venom on contact
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_unary(GpOpcode::Mov, O_VENOM, S_TOUCH_ENT));
    // Check if seeing a creature (S_VIS_CLASS == 1.0)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M0, S_VIS_CLASS, 1.0f));
    // Pursue visible prey: turn toward S_VIS_ANG * 2.5, full thrust, flash red warning glow
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M1, S_VIS_ANG, 2.5f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M2, S_CLOCK_SIN, 0.35f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M3, M0, M1, M2));
    // Avoid rocks if touching rock
    b.emit(gp_inst_imm(M4, -0.95f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, S_TOUCH_ROCK, M4, M3));
    // Full speed when chasing prey, cruising speed otherwise
    b.emit(gp_inst_imm(M5, 1.0f));
    b.emit(gp_inst_imm(M6, 0.75f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_THRUST, M0, M5, M6));
    // Aposematic flash while hunting
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_COLOR_R, M0, 0.45f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_GLOW, M0, 0.35f));
    // Reproduce when well fed
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.60f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.80f));
    sanitize_program(b.p);
    return b.p;
}

GpProgram make_armored_scavenger_program() noexcept {
    ProgBuilder b;
    // Always scavenge
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    // Hibernate if low energy and no detritus
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M0, S_ENERGY, 0.15f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_DETRITUS, 0.05f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DORMANT, M0, M1));
    // Slow down on detritus, cruise otherwise
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M2, S_DETRITUS, 0.15f));
    b.emit(gp_inst_imm(M3, 0.30f));
    b.emit(gp_inst_imm(M4, 0.75f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_THRUST, M2, M3, M4));
    // Patrol steering + rock avoidance
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M5, S_CLOCK_COS, 0.40f));
    b.emit(gp_inst_imm(M6, 0.90f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, S_TOUCH_ROCK, M6, M5));
    // Emit alarm pheromone 1 when injured (S_HP < 0.7)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M7, S_HP, 0.70f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PHERO1, M7, 0.65f));
    // Reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.60f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.80f));
    sanitize_program(b.p);
    return b.p;
}

GpProgram make_parasite_program() noexcept {
    ProgBuilder b;
    // Ingest and venom on contact
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_unary(GpOpcode::Mov, O_VENOM, S_TOUCH_ENT));
    // Detect visible creature
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M0, S_VIS_CLASS, 1.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_VIS_DIST, 0.35f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M2, M0, M1));
    // Latch if already latched, touching entity, or very close to visible creature
    b.emit(gp_inst_binary(GpOpcode::Max, M3, S_LATCH, S_TOUCH_ENT));
    b.emit(gp_inst_binary(GpOpcode::Max, O_LATCH, M3, M2));
    // Pursue host
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M4, S_VIS_ANG, 2.2f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M5, S_CLOCK_SIN, 0.45f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M6, M0, M4, M5));
    b.emit(gp_inst_imm(M7, 0.90f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, S_TOUCH_ROCK, M7, M6));
    b.emit(gp_inst_imm(O_THRUST, 0.90f));
    // Reproduce when full
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.60f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.78f));
    sanitize_program(b.p);
    return b.p;
}

GpProgram make_anchored_filter_program() noexcept {
    ProgBuilder b;
    // Always ready to anchor to nearby rock and ingest passing nutrients/detritus
    b.emit(gp_inst_imm(O_LATCH, 1.0f));
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    // Dormancy when dark and low energy
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M0, S_SUN, 0.08f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_ENERGY, 0.16f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DORMANT, M0, M1));
    // Launch spores when surplus energy
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SPORE, S_ENERGY, 0.72f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.85f));
    sanitize_program(b.p);
    return b.p;
}

GpProgram make_primordial_seed_program() noexcept {
    ProgBuilder b;
    // Minimal viable primordial seed (grazes, gentle drift-swim, reproduces when surplus)
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_imm(O_THRUST, 0.45f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_TURN, S_CLOCK_SIN, 0.30f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.76f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.58f));
    sanitize_program(b.p);
    return b.p;
}

} // namespace cc
