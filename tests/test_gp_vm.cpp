#include "test_framework.hpp"

#include "cc/gp_vm.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace {

void test_instruction_packing_and_immediates() {
    CC_CHECK_EQ(sizeof(cc::GpInstruction), 8U);

    CC_CHECK_NEAR(cc::gp_decode_imm(cc::gp_encode_imm(0.0f)), 0.0f, 1e-6f);
    CC_CHECK_NEAR(cc::gp_decode_imm(cc::gp_encode_imm(1.0f)), 1.0f, 1e-6f);
    CC_CHECK_NEAR(cc::gp_decode_imm(cc::gp_encode_imm(-1.5f)), -1.5f, 1e-6f);
    CC_CHECK_NEAR(cc::gp_decode_imm(cc::gp_encode_imm(0.25f)), 0.25f, 1e-6f);

    // Clamping extremes & NaN guard (no UB).
    CC_CHECK_EQ(cc::gp_encode_imm(500.0f), 32767);
    CC_CHECK_EQ(cc::gp_encode_imm(-500.0f), -32768);
    CC_CHECK_EQ(cc::gp_encode_imm(std::numeric_limits<float>::quiet_NaN()), 0);
    CC_CHECK_EQ(cc::gp_encode_imm(std::numeric_limits<float>::infinity()), 32767);
    CC_CHECK_EQ(cc::gp_encode_imm(-std::numeric_limits<float>::infinity()), -32768);

    // Register normalization ensures sensors [0..31] are strictly read-only.
    CC_CHECK_EQ(cc::gp_normalize_dst(cc::S_ENERGY), cc::M0);
    CC_CHECK_EQ(cc::gp_normalize_dst(cc::S_CLOCK_COS), cc::O_REPRO_SEX);
    CC_CHECK_EQ(cc::gp_normalize_dst(cc::O_THRUST), cc::O_THRUST);
    CC_CHECK_EQ(cc::gp_normalize_src(255U), 63U);
}

void test_all_opcodes_and_flags() {
    std::array<float, cc::kGpSensorCount> sensors{};
    sensors[cc::S_ENERGY] = 0.75f;
    sensors[cc::S_HP] = 0.25f;
    sensors[cc::S_PLANT] = 3.5f;
    sensors[cc::S_DETRITUS] = -4.0f;
    sensors[cc::S_SUN] = 0.0f;

    std::array<float, cc::kGpMemoryCount> mem{};
    std::array<float, cc::kGpOutputCount> out{};
    cc::GpVmDebugState dbg{};

    // Arithmetic & math ops
    cc::GpProgram p{};
    uint8_t n = 0;
    p.code[n++] = cc::gp_inst_imm(cc::M0, 2.5f);                                  // M0 = 2.5
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Add, cc::M1, cc::S_ENERGY, cc::S_HP); // M1 = 1.0
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Sub, cc::M2, cc::M0, cc::S_ENERGY);   // M2 = 1.75
    p.code[n++] = cc::gp_inst_binary_imm(cc::GpOpcode::Mul, cc::M3, cc::M0, 4.0f);       // M3 = 10.0
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Div, cc::M4, cc::M3, cc::M0);         // M4 = 4.0
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Div, cc::M5, cc::M3, cc::S_SUN);      // Div-by-0 -> 0.0
    p.code[n++] = cc::gp_inst_binary_imm(cc::GpOpcode::Mod, cc::M6, cc::S_PLANT, 1.0f);  // M6 = 0.5
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Mod, cc::M7, cc::S_PLANT, cc::S_SUN); // Mod-by-0 -> 0.0
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Neg, cc::M8, cc::M0);                  // M8 = -2.5
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Abs, cc::M9, cc::S_DETRITUS);          // M9 = 4.0
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Sqrt, cc::M10, cc::S_DETRITUS);        // Sqrt(|-4|) = 2.0
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Min, cc::M11, cc::M0, cc::M4);        // M11 = 2.5
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Max, cc::M12, cc::M0, cc::M4);        // M12 = 4.0
    // Clamp with inverted bounds [hi=1.0, lo=0.0] must still clamp safely to [0, 1]
    p.code[n++] = cc::gp_inst_ternary(cc::GpOpcode::Clamp, cc::M13, cc::M0, cc::M1, cc::S_SUN); // M13 = 1.0
    // NegA + NegB flags: (-S_ENERGY) + (-0.25) = -1.0
    p.code[n++] = cc::gp_inst_binary_imm(
        cc::GpOpcode::Add, cc::M14, cc::S_ENERGY, 0.25f, cc::kGpFlagNegA | cc::kGpFlagNegB
    );
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Sin, cc::O_THRUST, cc::S_SUN);         // sin(0) = 0
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Cos, cc::O_TURN, cc::S_SUN);           // cos(0) = 1
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Tanh, cc::O_INGEST, cc::M1);           // tanh(1) ~ 0.7616
    p.length = n;

    const uint32_t steps = cc::execute_gp_program(p, sensors, mem, out, &dbg);
    CC_CHECK_EQ(steps, static_cast<uint32_t>(n));
    CC_CHECK_NEAR(mem[0], 2.5f, 1e-4f);
    CC_CHECK_NEAR(mem[1], 1.0f, 1e-4f);
    CC_CHECK_NEAR(mem[2], 1.75f, 1e-4f);
    CC_CHECK_NEAR(mem[3], 10.0f, 1e-4f);
    CC_CHECK_NEAR(mem[4], 4.0f, 1e-4f);
    CC_CHECK_NEAR(mem[5], 0.0f, 1e-6f);
    CC_CHECK_NEAR(mem[6], 0.5f, 1e-4f);
    CC_CHECK_NEAR(mem[7], 0.0f, 1e-6f);
    CC_CHECK_NEAR(mem[8], -2.5f, 1e-4f);
    CC_CHECK_NEAR(mem[9], 4.0f, 1e-4f);
    CC_CHECK_NEAR(mem[10], 2.0f, 1e-4f);
    CC_CHECK_NEAR(mem[11], 2.5f, 1e-4f);
    CC_CHECK_NEAR(mem[12], 4.0f, 1e-4f);
    CC_CHECK_NEAR(mem[13], 1.0f, 1e-4f);
    CC_CHECK_NEAR(mem[14], -1.0f, 1e-4f);
    CC_CHECK_NEAR(out[0], 0.0f, 1e-5f);
    CC_CHECK_NEAR(out[1], 1.0f, 1e-5f);
    CC_CHECK_NEAR(out[2], std::tanh(1.0f), 1e-4f);

    // Comparisons, Select, Bitwise & Signal ops
    cc::GpProgram p2{};
    n = 0;
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::CmpLt, cc::M0, cc::S_HP, cc::S_ENERGY);  // 1
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::CmpLe, cc::M1, cc::S_ENERGY, cc::S_ENERGY); // 1
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::CmpGt, cc::M2, cc::S_HP, cc::S_ENERGY);  // 0
    p2.code[n++] = cc::gp_inst_binary_imm(cc::GpOpcode::CmpEq, cc::M3, cc::S_ENERGY, 0.75f); // 1
    p2.code[n++] = cc::gp_inst_ternary(cc::GpOpcode::Select, cc::M4, cc::M0, cc::S_ENERGY, cc::S_HP); // 0.75
    p2.code[n++] = cc::gp_inst_ternary(cc::GpOpcode::Select, cc::M5, cc::M2, cc::S_ENERGY, cc::S_HP); // 0.25
    // Bitwise Q8.8: 3.0 (0x0300) & 5.0 (0x0500) = 1.0 (0x0100); | = 7.0; ^ = 6.0
    p2.code[n++] = cc::gp_inst_imm(cc::M6, 3.0f);
    p2.code[n++] = cc::gp_inst_imm(cc::M7, 5.0f);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::BitAnd, cc::M8, cc::M6, cc::M7);  // 1.0
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::BitOr, cc::M9, cc::M6, cc::M7);   // 7.0
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::BitXor, cc::M10, cc::M6, cc::M7); // 6.0
    p2.code[n++] = cc::gp_inst_unary(cc::GpOpcode::BitNot, cc::M11, cc::M8);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Step, cc::M12, cc::S_ENERGY, cc::S_HP);  // +1.0
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Step, cc::M13, cc::S_HP, cc::S_ENERGY);  // -1.0
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Pulse, cc::M14, cc::M0, cc::M2);         // 1.0 (1 && <=0)
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Pulse, cc::M15, cc::M0, cc::M1);         // 0.0 (1 && 1)
    p2.length = n;

    mem.fill(0.0f);
    cc::execute_gp_program(p2, sensors, mem, out);
    CC_CHECK_NEAR(mem[0], 1.0f, 1e-6f);
    CC_CHECK_NEAR(mem[1], 1.0f, 1e-6f);
    CC_CHECK_NEAR(mem[2], 0.0f, 1e-6f);
    CC_CHECK_NEAR(mem[3], 1.0f, 1e-6f);
    CC_CHECK_NEAR(mem[4], 0.75f, 1e-4f);
    CC_CHECK_NEAR(mem[5], 0.25f, 1e-4f);
    CC_CHECK_NEAR(mem[8], 1.0f, 1e-4f);
    CC_CHECK_NEAR(mem[9], 7.0f, 1e-4f);
    CC_CHECK_NEAR(mem[10], 6.0f, 1e-4f);
    CC_CHECK(std::isfinite(mem[11]));
    CC_CHECK_NEAR(mem[12], 1.0f, 1e-6f);
    CC_CHECK_NEAR(mem[13], -1.0f, 1e-6f);
    CC_CHECK_NEAR(mem[14], 1.0f, 1e-6f);
    CC_CHECK_NEAR(mem[15], 0.0f, 1e-6f);
}

void test_persistent_memory_and_bounded_branching() {
    std::array<float, cc::kGpSensorCount> sensors{};
    std::array<float, cc::kGpMemoryCount> mem{};
    std::array<float, cc::kGpOutputCount> out{};

    // Persistent counter: M0 = M0 + 1; O_THRUST = M0 * 0.125 (exact dyadic Q8.8 constant)
    cc::GpProgram counter{};
    counter.code[0] = cc::gp_inst_binary_imm(cc::GpOpcode::Add, cc::M0, cc::M0, 1.0f);
    counter.code[1] = cc::gp_inst_binary_imm(cc::GpOpcode::Mul, cc::O_THRUST, cc::M0, 0.125f);
    counter.length = 2;

    for (int t = 1; t <= 5; ++t) {
        cc::execute_gp_program(counter, sensors, mem, out);
        CC_CHECK_NEAR(mem[0], static_cast<float>(t), 1e-4f);
        CC_CHECK_NEAR(out[0], static_cast<float>(t) * 0.125f, 1e-5f);
    }

    // Conditional skip with JmpIf / JmpIfNot
    cc::GpProgram branch_prog{};
    branch_prog.code[0] = cc::gp_inst_branch(cc::GpOpcode::JmpIf, cc::S_ENERGY, 2); // if energy > 0, skip pc=1
    branch_prog.code[1] = cc::gp_inst_imm(cc::O_THRUST, -1.0f);
    branch_prog.code[2] = cc::gp_inst_imm(cc::O_TURN, 0.5f);
    branch_prog.length = 3;

    sensors[cc::S_ENERGY] = 0.5f;
    cc::execute_gp_program(branch_prog, sensors, mem, out);
    CC_CHECK_NEAR(out[0], 0.0f, 1e-6f); // pc=1 was skipped; outputs start zeroed each tick!
    CC_CHECK_NEAR(out[1], 0.5f, 1e-4f);

    sensors[cc::S_ENERGY] = 0.0f;
    cc::execute_gp_program(branch_prog, sensors, mem, out);
    CC_CHECK_NEAR(out[0], -1.0f, 1e-4f);
    CC_CHECK_NEAR(out[1], 0.5f, 1e-4f);

    // Infinite backward loop MUST halt cleanly at exactly kMaxVmSteps!
    cc::GpProgram loop_prog{};
    loop_prog.code[0] = cc::gp_inst_binary_imm(cc::GpOpcode::Add, cc::M1, cc::M1, 1.0f);
    loop_prog.code[1] = cc::gp_inst_branch(cc::GpOpcode::Jmp, cc::S_ENERGY, -1);
    loop_prog.length = 2;

    mem.fill(0.0f);
    const uint32_t steps = cc::execute_gp_program(loop_prog, sensors, mem, out);
    CC_CHECK_EQ(steps, cc::kMaxVmSteps);
    CC_CHECK_NEAR(mem[1], static_cast<float>(cc::kMaxVmSteps / 2U), 1e-4f);

    // Negative out-of-bounds jump terminates immediately without UB.
    cc::GpProgram oob_prog{};
    oob_prog.code[0] = cc::gp_inst_branch(cc::GpOpcode::Jmp, cc::S_ENERGY, -50);
    oob_prog.code[1] = cc::gp_inst_imm(cc::O_THRUST, 1.0f);
    oob_prog.length = 2;
    const uint32_t oob_steps = cc::execute_gp_program(oob_prog, sensors, mem, out);
    CC_CHECK_EQ(oob_steps, 1U);
    CC_CHECK_NEAR(out[0], 0.0f, 1e-6f);
}

void test_nan_inf_and_empty_program_guards() {
    std::array<float, cc::kGpSensorCount> sensors{};
    sensors[cc::S_ENERGY] = std::numeric_limits<float>::quiet_NaN();
    sensors[cc::S_HP] = std::numeric_limits<float>::infinity();
    sensors[cc::S_PLANT] = -std::numeric_limits<float>::infinity();

    std::array<float, cc::kGpMemoryCount> mem{};
    mem[0] = std::numeric_limits<float>::quiet_NaN();
    mem[1] = 1e30f;

    std::array<float, cc::kGpOutputCount> out{};

    cc::GpProgram p{};
    p.code[0] = cc::gp_inst_binary(cc::GpOpcode::Mul, cc::M2, cc::M1, cc::M1); // 1e4 * 1e4 -> clamped to 1e4
    p.code[1] = cc::gp_inst_binary(cc::GpOpcode::Add, cc::O_THRUST, cc::S_ENERGY, cc::M0);
    p.code[2] = cc::GpInstruction{255U, 0U, 200U, 201U, 202U, 255U, 0}; // corrupt raw instruction
    p.length = 3;

    (void)cc::execute_gp_program(p, sensors, mem, out);
    for (float m : mem) {
        CC_CHECK(std::isfinite(m));
        CC_CHECK(std::abs(m) <= cc::kGpRegClamp + 1e-3f);
    }
    const cc::ActuatorState act = cc::actuators_from_gp_outputs(out);
    CC_CHECK(std::isfinite(act.thrust) && act.thrust >= -1.0f && act.thrust <= 1.0f);
    CC_CHECK(std::isfinite(act.turn) && act.turn >= -1.0f && act.turn <= 1.0f);

    // Empty program runs 0 steps and zeros outputs.
    cc::GpProgram empty{};
    empty.length = 0;
    const uint32_t s0 = cc::execute_gp_program(empty, sensors, mem, out);
    CC_CHECK_EQ(s0, 0U);
    for (float o : out) {
        CC_CHECK_NEAR(o, 0.0f, 1e-6f);
    }
}

void test_disassembler_and_archetype_programs() {
    const auto pred = cc::make_predator_program();
    const std::string text = cc::disassemble_program(pred);
    CC_CHECK(!text.empty());
    CC_CHECK(text.find("O_INGEST") != std::string::npos);
    CC_CHECK(text.find("S_VIS_CLASS") != std::string::npos);
    CC_CHECK(text.find("O_REPRO_SEX") != std::string::npos);

    // Branch disassembly includes goto target.
    const auto jmp_inst = cc::gp_inst_branch(cc::GpOpcode::JmpIfNot, cc::S_SUN, 3);
    const std::string jmp_str = cc::disassemble_instruction(jmp_inst, 4);
    CC_CHECK(jmp_str.find("04:") != std::string::npos);
    CC_CHECK(jmp_str.find("S_SUN") != std::string::npos);
    CC_CHECK(jmp_str.find("goto 7") != std::string::npos);

    // Verify Predator brain pursues visible creature and flashes warning glow.
    std::array<float, cc::kGpSensorCount> sensors{};
    sensors[cc::S_VIS_CLASS] = static_cast<float>(cc::VisionTargetClass::Creature);
    sensors[cc::S_VIS_ANG] = 0.4f;
    sensors[cc::S_VIS_DIST] = 0.3f;
    sensors[cc::S_ENERGY] = 0.85f;
    std::array<float, cc::kGpMemoryCount> mem{};
    std::array<float, cc::kGpOutputCount> out{};
    cc::execute_gp_program(pred, sensors, mem, out);
    const auto act_pred = cc::actuators_from_gp_outputs(out);
    CC_CHECK(act_pred.thrust > 0.9f);
    CC_CHECK(act_pred.turn > 0.5f);
    CC_CHECK(act_pred.color_glow > 0.2f);
    CC_CHECK(act_pred.want_reproduce_asexual);
    CC_CHECK(act_pred.want_reproduce_sexual);

    // Verify Autotroph brain hibernates in dark low-energy and launches spores when full.
    const auto aut = cc::make_autotroph_program();
    sensors.fill(0.0f);
    sensors[cc::S_SUN] = 0.02f;
    sensors[cc::S_ENERGY] = 0.10f;
    mem.fill(0.0f);
    cc::execute_gp_program(aut, sensors, mem, out);
    CC_CHECK(cc::actuators_from_gp_outputs(out).want_dormant);

    sensors[cc::S_SUN] = 0.95f;
    sensors[cc::S_ENERGY] = 0.90f;
    cc::execute_gp_program(aut, sensors, mem, out);
    const auto act_aut = cc::actuators_from_gp_outputs(out);
    CC_CHECK(!act_aut.want_dormant);
    CC_CHECK(act_aut.want_spore);
    CC_CHECK(act_aut.want_reproduce_asexual);
}

} // namespace

int main() {
    CC_RUN_TEST(test_instruction_packing_and_immediates);
    CC_RUN_TEST(test_all_opcodes_and_flags);
    CC_RUN_TEST(test_persistent_memory_and_bounded_branching);
    CC_RUN_TEST(test_nan_inf_and_empty_program_guards);
    CC_RUN_TEST(test_disassembler_and_archetype_programs);
    return cc_test::summary("test_gp_vm");
}
