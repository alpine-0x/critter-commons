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
    // Sensors [0..43]
    "S_ENERGY", "S_HP", "S_OXYGEN", "S_HYDRATION",
    "S_TOXIN", "S_SUN", "S_TEMP_DIFF", "S_NUTRIENT",
    "S_PLANT", "S_DETRITUS", "S_WATER_DEPTH", "S_SLOPE_FWD",
    "S_PITCH", "S_LIMB_CONTACT", "S_FLOW_FWD", "S_FLOW_LAT",
    "S_PHERO0", "S_PHERO1", "S_PHERO2", "S_P0_LAT",
    "S_P1_LAT", "S_VIS_DIST", "S_VIS_ANG", "S_VIS_PITCH",
    "S_VIS_R", "S_VIS_G", "S_VIS_B", "S_VIS_CLASS",
    "S_TOUCH_ENT", "S_LATCH", "S_CLOCK_SIN", "S_CLOCK_COS",
    "S_SOCIAL_ANG", "S_SOCIAL_DIST", "S_KIN_DENSITY", "S_VIS_REL",
    "S_DOM_DIFF", "S_PACK_TGT_ANG", "S_ALARM", "S_SOCIAL_ROLE",
    "S_ALTITUDE", "S_UPDRAFT", "S_MICRO_DIST", "S_MICRO_ANG",
    // Memory [44..59]
    "M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "M8", "M9", "M10", "M11", "M12", "M13", "M14", "M15",
    // Outputs [60..79]
    "O_GAIT_DRIVE", "O_TURN", "O_PITCH_JUMP", "O_LIMB_ACTION",
    "O_INGEST", "O_LATCH", "O_VENOM", "O_PHERO0",
    "O_PHERO1", "O_PHERO2", "O_COLOR_RGB", "O_GLOW",
    "O_DORMANT", "O_SPORE", "O_REPRO_ASEX", "O_REPRO_SEX",
    "O_SOCIAL_COHESION", "O_SOCIAL_SIGNAL", "O_SHARE_CARE", "O_DOMINANCE",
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
    act.gait_drive = clamp_finite(outputs[0], -1.0f, 1.0f);
    act.thrust = act.gait_drive;
    act.turn = clamp_finite(outputs[1], -1.0f, 1.0f);
    act.pitch_jump = clamp_finite(outputs[2], -1.0f, 1.0f);
    act.limb_action = clamp_finite(outputs[3], -1.0f, 1.0f);
    act.ingest = clamp_finite(outputs[4], 0.0f, 1.0f);
    act.latch = clamp_finite(outputs[5], 0.0f, 1.0f);
    act.venom = clamp_finite(outputs[6], 0.0f, 1.0f);
    act.pheromone_emit[0] = clamp_finite(outputs[7], 0.0f, 1.0f);
    act.pheromone_emit[1] = clamp_finite(outputs[8], 0.0f, 1.0f);
    act.pheromone_emit[2] = clamp_finite(outputs[9], 0.0f, 1.0f);
    act.color_shift = clamp_finite(outputs[10], -1.0f, 1.0f);
    if (act.color_shift >= 0.0f) {
        act.color_shift_r = act.color_shift;
        act.color_shift_g = -0.25f * act.color_shift;
        act.color_shift_b = -0.50f * act.color_shift;
    } else {
        act.color_shift_r = 0.50f * act.color_shift;
        act.color_shift_g = -0.25f * act.color_shift;
        act.color_shift_b = -0.85f * act.color_shift;
    }
    act.color_glow = clamp_finite(outputs[11], 0.0f, 1.0f);
    act.want_dormant = std::isfinite(outputs[12]) && outputs[12] > 0.5f;
    act.want_spore = std::isfinite(outputs[13]) && outputs[13] > 0.5f;
    act.want_reproduce_asexual = std::isfinite(outputs[14]) && outputs[14] > 0.5f;
    act.want_reproduce_sexual = std::isfinite(outputs[15]) && outputs[15] > 0.5f;
    act.social_cohesion = clamp_finite(outputs[16], -1.0f, 1.0f);
    act.social_signal = clamp_finite(outputs[17], -1.0f, 1.0f);
    act.share_care = clamp_finite(outputs[18], 0.0f, 1.0f);
    act.dominance_act = clamp_finite(outputs[19], 0.0f, 1.0f);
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
// 8 Multi-Habitat 3D Primordial Archetype GP Programs + Aquatic-Origin Seed
// ============================================================================

// 1. Aquatic Grazer: swims underwater in cohesive shoals, avoids shallow land/cliffs, grazes algae, reacts to alarm.
GpProgram make_aquatic_grazer_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_imm(O_SOCIAL_COHESION, 0.85f));
    // Alarm check (local alarm or injured)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M0, S_ALARM, 0.25f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_HP, 0.65f));
    b.emit(gp_inst_binary(GpOpcode::Max, M0, M0, M1));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_SOCIAL_SIGNAL, M0, 0.85f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PHERO1, M0, 0.60f));
    // Slow down on rich plant patches to graze efficiently; sprint on alarm; cruise otherwise
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M2, S_PLANT, 0.20f));
    b.emit(gp_inst_imm(M3, 0.22f));
    b.emit(gp_inst_imm(M4, 0.65f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M13, M2, M3, M4));
    b.emit(gp_inst_imm(M14, 0.95f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M0, M14, M13));
    // Detect shore / steep slope hazard
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M5, S_WATER_DEPTH, 0.06f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M6, S_SLOPE_FWD, 0.38f));
    b.emit(gp_inst_binary(GpOpcode::Max, M7, M5, M6));
    // Dive back to depth if too shallow
    b.emit(gp_inst_imm(M8, -0.45f));
    b.emit(gp_inst_imm(M9, 0.0f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_PITCH_JUMP, M5, M8, M9));
    // Shoal steering: food pheromone + social anchor pull + clock patrol, overridden by hazard turn
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M10, S_P0_LAT, 2.8f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M11, S_CLOCK_SIN, 0.22f));
    b.emit(gp_inst_binary(GpOpcode::Add, M10, M10, M11));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M15, S_SOCIAL_DIST, 0.25f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M13, S_SOCIAL_ANG, 1.35f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M13, M13, M15));
    b.emit(gp_inst_binary(GpOpcode::Add, M10, M10, M13));
    b.emit(gp_inst_imm(M12, 0.95f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M7, M12, M10));
    // Food trail pheromone on rich patches
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PHERO0, M2, 0.50f));
    // Parental care & rival dominance response
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SHARE_CARE, S_ENERGY, 0.55f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M14, S_VIS_REL, 3.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M15, S_DOM_DIFF, 0.20f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DOMINANCE, M14, M15));
    // Reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.50f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.68f));
    sanitize_program(b.p);
    return b.p;
}

// 2. Aquatic Hunter: cooperative pod predator; filters prey by social relation, rallies to pack targets, spars for Alpha.
GpProgram make_aquatic_hunter_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_imm(O_SOCIAL_COHESION, 0.65f));
    b.emit(gp_inst_unary(GpOpcode::Mov, O_VENOM, S_TOUCH_ENT));
    // Detect visible non-groupmate prey (S_VIS_CLASS == 1 && S_VIS_REL == 4)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M0, S_VIS_CLASS, 1.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M14, S_VIS_REL, 4.0f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M0, M0, M14));
    // Broadcast hunt rally signal when visually locked on prey
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_SOCIAL_SIGNAL, M0, 0.85f));
    // Strike/jaw lunge when prey close or touching
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_VIS_DIST, 0.35f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M2, M0, M1));
    b.emit(gp_inst_binary(GpOpcode::Max, O_LIMB_ACTION, M2, S_TOUCH_ENT));
    // Pack target rally check when no direct visual prey
    b.emit(gp_inst_unary(GpOpcode::Abs, M14, S_PACK_TGT_ANG));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M14, M14, 0.01f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M15, S_PACK_TGT_ANG, 2.2f));
    // Steering toward prey yaw, else pack rally, else clock patrol; avoid shallow land / steep walls
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M3, S_VIS_ANG, 2.5f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M4, S_CLOCK_SIN, 0.35f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M4, M14, M15, M4));
    b.emit(gp_inst_ternary(GpOpcode::Select, M5, M0, M3, M4));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M6, S_WATER_DEPTH, 0.06f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M7, S_SLOPE_FWD, 0.42f));
    b.emit(gp_inst_binary(GpOpcode::Max, M8, M6, M7));
    b.emit(gp_inst_imm(M9, -0.95f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M8, M9, M5));
    // 3D vertical pitch tracking toward prey, or dive away from shallow surface
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M10, S_VIS_PITCH, 2.0f));
    b.emit(gp_inst_imm(M11, -0.40f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_PITCH_JUMP, M6, M11, M10));
    // Sprint while hunting or rallying, cruise otherwise
    b.emit(gp_inst_binary(GpOpcode::Max, M15, M0, M14));
    b.emit(gp_inst_imm(M12, 1.0f));
    b.emit(gp_inst_imm(M13, 0.75f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M15, M12, M13));
    // Aposematic flash while hunting
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_COLOR_RGB, M0, 0.55f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_GLOW, M0, 0.35f));
    // Parental care & Alpha dominance sparring
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SHARE_CARE, S_ENERGY, 0.55f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M14, S_VIS_REL, 3.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M15, S_HP, 0.55f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DOMINANCE, M14, M15));
    // Reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.52f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.70f));
    sanitize_program(b.p);
    return b.p;
}

// 3. Kelp Autotroph: holds fast underwater, sways fronds gently, hibernates in dark, launches spores.
GpProgram make_kelp_autotroph_program() noexcept {
    ProgBuilder b;
    // Anchor holdfast when underwater
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_LATCH, S_WATER_DEPTH, 0.02f));
    // Gentle frond sway in sunlight
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_GAIT_DRIVE, S_CLOCK_SIN, 0.20f));
    // Dormancy when dark and low energy
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M0, S_SUN, 0.08f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_ENERGY, 0.18f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DORMANT, M0, M1));
    // Launch spores & reproduce when surplus energy
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SPORE, S_ENERGY, 0.65f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.72f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.54f));
    sanitize_program(b.p);
    return b.p;
}

// 4. Amphibious Crawler: transitions seamlessly between shallows & meadows, seeks moisture when drying out.
GpProgram make_amphibious_crawler_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    // Total local food = S_PLANT + S_DETRITUS
    b.emit(gp_inst_binary(GpOpcode::Add, M0, S_PLANT, S_DETRITUS));
    // Slow down on food unless dehydrated; keep foraging if barren
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M3, M0, 0.20f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M4, S_HYDRATION, 0.35f));
    b.emit(gp_inst_imm(M5, 0.22f));
    b.emit(gp_inst_imm(M6, 0.65f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M7, M3, M5, M6));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M4, M6, M7));
    // Turn away from very steep cliffs (> 0.55) or when dehydrated and heading uphill
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M8, S_SLOPE_FWD, 0.55f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M9, S_SLOPE_FWD, 0.05f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M10, M4, M9));
    b.emit(gp_inst_binary(GpOpcode::Max, M11, M8, M10));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M12, S_CLOCK_SIN, 0.35f));
    b.emit(gp_inst_imm(M13, 0.90f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M11, M13, M12));
    // Hop slightly over rough terrain when limbs in contact
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PITCH_JUMP, S_PITCH, -0.4f));
    // Family cohesion & strong parental care
    b.emit(gp_inst_imm(O_SOCIAL_COHESION, 0.55f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SHARE_CARE, S_ENERGY, 0.50f));
    // Reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.50f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.68f));
    sanitize_program(b.p);
    return b.p;
}

// 5. Coastal Parasite: pursues nearby hosts in 3D, latches on with Grip, siphons & injects venom.
GpProgram make_coastal_parasite_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_unary(GpOpcode::Mov, O_VENOM, S_TOUCH_ENT));
    // Detect visible creature
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M0, S_VIS_CLASS, 1.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_VIS_DIST, 0.35f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M2, M0, M1));
    // Latch if already latched, touching entity, or close to visible host
    b.emit(gp_inst_binary(GpOpcode::Max, M3, S_LATCH, S_TOUCH_ENT));
    b.emit(gp_inst_binary(GpOpcode::Max, O_LATCH, M3, M2));
    b.emit(gp_inst_unary(GpOpcode::Mov, O_LIMB_ACTION, O_LATCH));
    // Track host yaw & pitch; avoid steep cliffs
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M4, S_VIS_ANG, 2.2f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M5, S_CLOCK_SIN, 0.45f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M6, M0, M4, M5));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M7, S_SLOPE_FWD, 0.55f));
    b.emit(gp_inst_imm(M8, 0.90f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M7, M8, M6));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PITCH_JUMP, S_VIS_PITCH, 1.8f));
    b.emit(gp_inst_imm(O_GAIT_DRIVE, 0.90f));
    // Reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.52f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.70f));
    sanitize_program(b.p);
    return b.p;
}

// 6. Quadruped Meadow Grazer: herding land herbivore; steers with herd/Alpha, bursts on alarm, cares for calves, spars rivals.
GpProgram make_quadruped_grazer_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_imm(O_SOCIAL_COHESION, 0.85f));
    // Alarm & injury flight trigger
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M0, S_ALARM, 0.25f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_HP, 0.65f));
    b.emit(gp_inst_binary(GpOpcode::Max, M0, M0, M1));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_SOCIAL_SIGNAL, M0, 0.85f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PHERO1, M0, 0.65f));
    // Slow down to graze lush meadows; sprint on alarm; cruise when searching
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M2, S_PLANT, 0.20f));
    b.emit(gp_inst_imm(M3, 0.22f));
    b.emit(gp_inst_imm(M4, 0.65f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M13, M2, M3, M4));
    b.emit(gp_inst_imm(M14, 0.95f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M0, M14, M13));
    // Water / low-oxygen / steep-cliff avoidance
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M5, S_WATER_DEPTH, 0.04f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M6, S_OXYGEN, 0.55f));
    b.emit(gp_inst_binary(GpOpcode::Max, M7, M5, M6));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M8, S_SLOPE_FWD, 0.45f));
    b.emit(gp_inst_binary(GpOpcode::Max, M9, M7, M8));
    // Pitch/hop upward if caught in water
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PITCH_JUMP, M7, 0.80f));
    // Herd steering: follow food trail + herd/Alpha pull when drifted + patrol
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M10, S_P0_LAT, 2.6f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M11, S_CLOCK_SIN, 0.22f));
    b.emit(gp_inst_binary(GpOpcode::Add, M10, M10, M11));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M15, S_SOCIAL_DIST, 0.25f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M13, S_SOCIAL_ANG, 1.45f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M13, M13, M15));
    b.emit(gp_inst_binary(GpOpcode::Add, M10, M10, M13));
    b.emit(gp_inst_imm(M12, 0.95f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M9, M12, M10));
    // Emit food pheromone on rich vegetation
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PHERO0, M2, 0.50f));
    // Parental care & Alpha rival sparring
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SHARE_CARE, S_ENERGY, 0.55f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M14, S_VIS_REL, 3.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M15, S_DOM_DIFF, 0.20f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DOMINANCE, M14, M15));
    // Reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.50f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.68f));
    sanitize_program(b.p);
    return b.p;
}

// 7. Raptorial Land Predator: pack-hunting sprinter; filters prey by social relation, rallies to pack targets, cares for cubs, spars for Alpha.
GpProgram make_raptorial_predator_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_imm(O_SOCIAL_COHESION, 0.72f));
    b.emit(gp_inst_unary(GpOpcode::Mov, O_VENOM, S_TOUCH_ENT));
    // Visible non-groupmate prey check (S_VIS_CLASS == 1 && S_VIS_REL == 4)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M0, S_VIS_CLASS, 1.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M14, S_VIS_REL, 4.0f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M0, M0, M14));
    // Rally packmates on visual prey lock
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_SOCIAL_SIGNAL, M0, 0.90f));
    // Pounce when close & grounded (S_VIS_DIST < 0.40 && S_LIMB_CONTACT > 0.20)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_VIS_DIST, 0.40f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M2, S_LIMB_CONTACT, 0.20f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M3, M0, M1));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_PITCH_JUMP, M3, M2));
    // Strike raptorial forelimbs when very close or touching prey
    b.emit(gp_inst_binary(GpOpcode::Max, O_LIMB_ACTION, M3, S_TOUCH_ENT));
    // Pack target rally check when no direct visual prey
    b.emit(gp_inst_unary(GpOpcode::Abs, M14, S_PACK_TGT_ANG));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M14, M14, 0.01f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M15, S_PACK_TGT_ANG, 2.3f));
    // Steer toward prey, else pack target, else patrol; avoid deep water & cliffs
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M4, S_VIS_ANG, 2.6f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M5, S_CLOCK_SIN, 0.35f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M5, M14, M15, M5));
    b.emit(gp_inst_ternary(GpOpcode::Select, M6, M0, M4, M5));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M7, S_WATER_DEPTH, 0.08f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M8, S_SLOPE_FWD, 0.55f));
    b.emit(gp_inst_binary(GpOpcode::Max, M9, M7, M8));
    b.emit(gp_inst_imm(M10, -0.95f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M9, M10, M6));
    // Sprint on hunt or pack rally
    b.emit(gp_inst_binary(GpOpcode::Max, M15, M0, M14));
    b.emit(gp_inst_imm(M11, 1.0f));
    b.emit(gp_inst_imm(M12, 0.72f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M15, M11, M12));
    // Aposematic flash
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_COLOR_RGB, M0, 0.65f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_GLOW, M0, 0.30f));
    // Parental care & Alpha dominance sparring
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SHARE_CARE, S_ENERGY, 0.55f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M14, S_VIS_REL, 3.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M15, S_HP, 0.55f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DOMINANCE, M14, M15));
    // Reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.52f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.70f));
    sanitize_program(b.p);
    return b.p;
}

// 8. Armored Scavenger: crawls cliffs with Grip anchor, scavenges detritus, emits alarm pheromone 1 when hurt.
GpProgram make_armored_scavenger_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    // Slow down on detritus; keep foraging when barren
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M2, S_DETRITUS, 0.12f));
    b.emit(gp_inst_imm(M3, 0.22f));
    b.emit(gp_inst_imm(M4, 0.65f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M2, M3, M4));
    // Engage Grip climbing anchor on steep terrain (> 0.40)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_LATCH, S_SLOPE_FWD, 0.40f));
    // Clamp claws defensively on entity contact
    b.emit(gp_inst_unary(GpOpcode::Mov, O_LIMB_ACTION, S_TOUCH_ENT));
    // Avoid deep water (> 0.15); patrol otherwise
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M5, S_WATER_DEPTH, 0.15f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M6, S_CLOCK_COS, 0.40f));
    b.emit(gp_inst_imm(M7, 0.90f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M5, M7, M6));
    // Emit alarm pheromone 1 when injured (S_HP < 0.70)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M8, S_HP, 0.70f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PHERO1, M8, 0.65f));
    // Territorial dominance challenge
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M9, S_VIS_REL, 3.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M10, S_HP, 0.55f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DOMINANCE, M9, M10));
    // Reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.52f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.70f));
    sanitize_program(b.p);
    return b.p;
}

// 9. Sky Glider: soars on thermals, maintains cruise altitude, dips toward micro-fauna swarms, flocks with kin.
GpProgram make_sky_glider_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_imm(O_SOCIAL_COHESION, 0.70f));
    // Thermal check (S_UPDRAFT > 0.25) -> glide gently; low altitude (< 0.16) or submerged -> flap strongly
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M0, S_UPDRAFT, 0.25f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_ALTITUDE, 0.16f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M2, S_WATER_DEPTH, 0.01f));
    b.emit(gp_inst_binary(GpOpcode::Max, M1, M1, M2));
    b.emit(gp_inst_imm(M3, 0.28f));
    b.emit(gp_inst_imm(M4, 0.68f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M5, M0, M3, M4));
    b.emit(gp_inst_imm(M6, 0.96f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M1, M6, M5));
    // Altitude hold: climb when below target (0.28), dip gently toward nearby micro-fauna (S_MICRO_DIST < 0.75)
    b.emit(gp_inst_binary_imm(GpOpcode::Sub, M7, S_ALTITUDE, 0.28f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M7, M7, -2.4f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M8, S_MICRO_DIST, 0.75f));
    b.emit(gp_inst_imm(M9, -0.35f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M10, M8, M9, M7));
    b.emit(gp_inst_imm(M11, 0.85f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_PITCH_JUMP, M1, M11, M10));
    // Steer toward micro-fauna swarms, else flock/soar patrol
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M12, S_MICRO_ANG, 2.2f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M13, S_CLOCK_SIN, 0.35f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M14, S_SOCIAL_DIST, 0.28f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M15, S_SOCIAL_ANG, 1.25f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M15, M15, M14));
    b.emit(gp_inst_binary(GpOpcode::Add, M13, M13, M15));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M8, M12, M13));
    // Flock trail & reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PHERO0, M8, 0.45f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SHARE_CARE, S_ENERGY, 0.55f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.50f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.66f));
    sanitize_program(b.p);
    return b.p;
}

// 10. Aerial Raptor: cruises high, locks onto visible prey or micro-insects, dives with pitch control & talon strike.
GpProgram make_aerial_raptor_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_imm(O_SOCIAL_COHESION, 0.30f));
    // Visible non-groupmate prey lock (S_VIS_CLASS == 1 && S_VIS_REL == 4)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M0, S_VIS_CLASS, 1.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M1, S_VIS_REL, 4.0f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M0, M0, M1));
    // Fallback micro-fauna lock (S_MICRO_DIST < 0.60)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M2, S_MICRO_DIST, 0.60f));
    // Talon strike when close to prey or touching
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M3, S_VIS_DIST, 0.35f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M3, M0, M3));
    b.emit(gp_inst_binary(GpOpcode::Max, O_LIMB_ACTION, M3, S_TOUCH_ENT));
    // Steering: visual prey > micro-fauna > circling patrol
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M4, S_VIS_ANG, 2.5f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M5, S_MICRO_ANG, 2.1f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M6, S_CLOCK_SIN, 0.42f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M7, M2, M5, M6));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M0, M4, M7));
    // Altitude & dive pitch control: emergency climb if too low (< 0.12) or touching water
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M8, S_ALTITUDE, 0.12f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M9, S_WATER_DEPTH, 0.01f));
    b.emit(gp_inst_binary(GpOpcode::Max, M8, M8, M9));
    b.emit(gp_inst_binary_imm(GpOpcode::Sub, M10, S_ALTITUDE, 0.35f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M10, M10, -2.2f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M11, S_VIS_PITCH, 1.8f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M12, M0, M11, M10));
    b.emit(gp_inst_imm(M13, 0.90f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_PITCH_JUMP, M8, M13, M12));
    // Gait drive: high flapping on climb/hunt, cruise otherwise
    b.emit(gp_inst_binary(GpOpcode::Max, M14, M0, M8));
    b.emit(gp_inst_imm(M15, 1.0f));
    b.emit(gp_inst_imm(M6, 0.72f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M14, M15, M6));
    // Aposematic flash while diving
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_COLOR_RGB, M0, 0.60f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SHARE_CARE, S_ENERGY, 0.55f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.52f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.70f));
    sanitize_program(b.p);
    return b.p;
}

// 11. Hover Pollinator / Insect: agile buzzing flight at low canopy height, descends to graze plants, flees alarm, breeds fast.
GpProgram make_hover_insect_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_imm(O_SOCIAL_COHESION, 0.55f));
    // Danger check: alarm or injured
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M0, S_ALARM, 0.20f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_HP, 0.70f));
    b.emit(gp_inst_binary(GpOpcode::Max, M0, M0, M1));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_SOCIAL_SIGNAL, M0, 0.80f));
    // Rich plant patch below -> descend gently to graze; else maintain low canopy altitude (0.14)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M2, S_PLANT, 0.16f));
    b.emit(gp_inst_binary_imm(GpOpcode::Sub, M3, S_ALTITUDE, 0.14f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M3, M3, -3.0f));
    b.emit(gp_inst_imm(M4, -0.45f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M5, M2, M4, M3));
    // Climb away from water or danger
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M6, S_WATER_DEPTH, 0.01f));
    b.emit(gp_inst_binary(GpOpcode::Max, M7, M6, M0));
    b.emit(gp_inst_imm(M8, 0.90f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_PITCH_JUMP, M7, M8, M5));
    // Buzzing drive: slow to graze on rich plants, full speed when fleeing or foraging
    b.emit(gp_inst_imm(M9, 0.45f));
    b.emit(gp_inst_imm(M10, 0.88f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M11, M2, M9, M10));
    b.emit(gp_inst_imm(M12, 1.0f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M7, M12, M11));
    // Steer with food pheromone + rapid zig-zag search; turn away from water
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M13, S_P0_LAT, 2.8f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M14, S_CLOCK_SIN, 0.65f));
    b.emit(gp_inst_binary(GpOpcode::Add, M13, M13, M14));
    b.emit(gp_inst_imm(M15, 0.95f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M6, M15, M13));
    // Food trail pheromone & rapid r-strategist reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PHERO0, M2, 0.60f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.46f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.52f));
    sanitize_program(b.p);
    return b.p;
}

// 12. Abyssal Serpent: deep-water undulating hunter chasing zooplankton or prey, pulsing bioluminescent glow in dark water.
GpProgram make_abyssal_serpent_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_unary(GpOpcode::Mov, O_VENOM, S_TOUCH_ENT));
    // Visible prey (S_VIS_CLASS == 1 && S_VIS_REL == 4) or nearby micro-plankton (S_MICRO_DIST < 0.70)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M0, S_VIS_CLASS, 1.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpEq, M1, S_VIS_REL, 4.0f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M0, M0, M1));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M2, S_MICRO_DIST, 0.70f));
    // Bite/strike when close
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M3, S_VIS_DIST, 0.35f));
    b.emit(gp_inst_binary(GpOpcode::Mul, M3, M0, M3));
    b.emit(gp_inst_binary(GpOpcode::Max, O_LIMB_ACTION, M3, S_TOUCH_ENT));
    // Steer: prey > micro-plankton > smooth serpentine sweep; avoid shallow land
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M4, S_VIS_ANG, 2.3f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M5, S_MICRO_ANG, 2.0f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M6, S_CLOCK_SIN, 0.45f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M7, M2, M5, M6));
    b.emit(gp_inst_ternary(GpOpcode::Select, M8, M0, M4, M7));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M9, S_WATER_DEPTH, 0.08f));
    b.emit(gp_inst_imm(M10, -0.95f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M9, M10, M8));
    // Dive deeper when too shallow, else track prey pitch
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M11, S_VIS_PITCH, 1.8f));
    b.emit(gp_inst_imm(M12, -0.55f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_PITCH_JUMP, M9, M12, M11));
    // Undulation drive
    b.emit(gp_inst_binary(GpOpcode::Max, M13, M0, M2));
    b.emit(gp_inst_imm(M14, 0.95f));
    b.emit(gp_inst_imm(M15, 0.68f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M13, M14, M15));
    // Bioluminescent lure glow in dim/deep water when hunting
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M14, S_SUN, 0.55f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_GLOW, M14, 0.75f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.52f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.70f));
    sanitize_program(b.p);
    return b.p;
}

// 13. Saltatorial Hopper: stalks micro-insects & grazes marsh/meadow plants, fires synchronized leaps on prey or alarm.
GpProgram make_saltatorial_hopper_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_imm(O_SOCIAL_COHESION, 0.35f));
    // Alarm/injury or nearby micro-prey triggers explosive synchronized hop
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M0, S_ALARM, 0.25f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_HP, 0.65f));
    b.emit(gp_inst_binary(GpOpcode::Max, M0, M0, M1));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M2, S_MICRO_DIST, 0.55f));
    b.emit(gp_inst_binary(GpOpcode::Max, M3, M0, M2));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M4, S_LIMB_CONTACT, 0.15f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_PITCH_JUMP, M3, M4));
    // Slow down on rich plant patches unless stalking or fleeing
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M5, S_PLANT, 0.22f));
    b.emit(gp_inst_imm(M6, 0.22f));
    b.emit(gp_inst_imm(M7, 0.72f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M8, M5, M6, M7));
    b.emit(gp_inst_imm(M9, 0.98f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_GAIT_DRIVE, M3, M9, M8));
    // Steer toward micro-prey, else patrol; avoid deep water (> 0.25) & steep cliffs
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M10, S_MICRO_ANG, 2.4f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M11, S_CLOCK_SIN, 0.35f));
    b.emit(gp_inst_ternary(GpOpcode::Select, M12, M2, M10, M11));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M13, S_WATER_DEPTH, 0.25f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, M14, S_SLOPE_FWD, 0.52f));
    b.emit(gp_inst_binary(GpOpcode::Max, M13, M13, M14));
    b.emit(gp_inst_imm(M15, 0.92f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M13, M15, M12));
    // Reproduction
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.50f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.66f));
    sanitize_program(b.p);
    return b.p;
}

// 14. Canopy Flora: anchors to dry land, photosynthesizes in daylight, sleeps in dark, disperses wind spores & defends with venom.
GpProgram make_canopy_flora_program() noexcept {
    ProgBuilder b;
    // Anchor roots on dry land (S_WATER_DEPTH <= 0.02)
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLe, O_LATCH, S_WATER_DEPTH, 0.02f));
    // Defensive venom activation on contact
    b.emit(gp_inst_unary(GpOpcode::Mov, O_VENOM, S_TOUCH_ENT));
    // Gentle frond sway in sun
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_GAIT_DRIVE, S_CLOCK_SIN, 0.12f));
    // Dormancy in darkness when energy is modest
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M0, S_SUN, 0.10f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_ENERGY, 0.28f));
    b.emit(gp_inst_binary(GpOpcode::Mul, O_DORMANT, M0, M1));
    // Launch wind-dispersed spores & reproduce on surplus energy
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_SPORE, S_ENERGY, 0.62f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.72f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.54f));
    sanitize_program(b.p);
    return b.p;
}

// 15. Aquatic-Origin Seed: minimal evolvable aquatic primordial ancestor.
GpProgram make_aquatic_origin_seed_program() noexcept {
    ProgBuilder b;
    b.emit(gp_inst_imm(O_INGEST, 1.0f));
    b.emit(gp_inst_imm(O_GAIT_DRIVE, 0.50f));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, M0, S_CLOCK_SIN, 0.30f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpLt, M1, S_WATER_DEPTH, 0.05f));
    b.emit(gp_inst_imm(M2, 0.85f));
    b.emit(gp_inst_ternary(GpOpcode::Select, O_TURN, M1, M2, M0));
    b.emit(gp_inst_binary_imm(GpOpcode::Mul, O_PITCH_JUMP, M1, -0.35f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_ASEX, S_ENERGY, 0.68f));
    b.emit(gp_inst_binary_imm(GpOpcode::CmpGt, O_REPRO_SEX, S_ENERGY, 0.50f));
    sanitize_program(b.p);
    return b.p;
}

GpProgram make_archetype_program(uint32_t archetype_idx) noexcept {
    switch (archetype_idx % kArchetypeCount) {
        case 0U: return make_aquatic_grazer_program();
        case 1U: return make_aquatic_hunter_program();
        case 2U: return make_kelp_autotroph_program();
        case 3U: return make_amphibious_crawler_program();
        case 4U: return make_coastal_parasite_program();
        case 5U: return make_quadruped_grazer_program();
        case 6U: return make_raptorial_predator_program();
        case 7U: return make_armored_scavenger_program();
        case 8U: return make_sky_glider_program();
        case 9U: return make_aerial_raptor_program();
        case 10U: return make_hover_insect_program();
        case 11U: return make_abyssal_serpent_program();
        case 12U: return make_saltatorial_hopper_program();
        default: return make_canopy_flora_program();
    }
}

} // namespace cc
