#include "test_framework.hpp"

#include "cc/gp_vm.hpp"

#include <cmath>
#include <limits>
#include <set>
#include <string>

namespace {

void test_instruction_packing_and_immediates() {
    CC_CHECK_EQ(sizeof(cc::GpInstruction), 8U);

    CC_CHECK_NEAR(cc::gp_decode_imm(cc::gp_encode_imm(0.0f)), 0.0f, 1e-6f);
    CC_CHECK_NEAR(cc::gp_decode_imm(cc::gp_encode_imm(1.0f)), 1.0f, 1e-6f);
    CC_CHECK_NEAR(cc::gp_decode_imm(cc::gp_encode_imm(-1.5f)), -1.5f, 1e-6f);
    CC_CHECK_NEAR(cc::gp_decode_imm(cc::gp_encode_imm(0.25f)), 0.25f, 1e-6f);

    CC_CHECK_EQ(cc::gp_encode_imm(500.0f), 32767);
    CC_CHECK_EQ(cc::gp_encode_imm(-500.0f), -32768);
    CC_CHECK_EQ(cc::gp_encode_imm(std::numeric_limits<float>::quiet_NaN()), 0);
    CC_CHECK_EQ(cc::gp_encode_imm(std::numeric_limits<float>::infinity()), 32767);
    CC_CHECK_EQ(cc::gp_encode_imm(-std::numeric_limits<float>::infinity()), -32768);

    // Register normalization ensures sensors [0..39] are strictly read-only.
    CC_CHECK_EQ(cc::gp_normalize_dst(cc::S_ENERGY), cc::M0);
    CC_CHECK_EQ(cc::gp_normalize_dst(cc::S_SOCIAL_ROLE), static_cast<uint8_t>(cc::kGpMemoryBase + (cc::S_SOCIAL_ROLE % cc::kGpWritableCount)));
    CC_CHECK_EQ(cc::gp_normalize_dst(cc::O_GAIT_DRIVE), cc::O_GAIT_DRIVE);
    CC_CHECK_EQ(cc::gp_normalize_dst(cc::O_DOMINANCE), cc::O_DOMINANCE);
    CC_CHECK_EQ(cc::gp_normalize_src(255U), static_cast<uint8_t>(255U % cc::kGpTotalRegs));

    // All 80 register names must be unique and include all 3D + social + aerial sensors/outputs.
    std::set<std::string> reg_names;
    for (uint8_t r = 0; r < cc::kGpTotalRegs; ++r) {
        const char* rn = cc::gp_register_name(r);
        CC_CHECK(rn != nullptr && std::string(rn).size() > 0);
        reg_names.insert(rn);
    }
    CC_CHECK_EQ(reg_names.size(), 80U);
    CC_CHECK(std::string(cc::gp_register_name(cc::S_ALTITUDE)) == "S_ALTITUDE");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_UPDRAFT)) == "S_UPDRAFT");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_MICRO_DIST)) == "S_MICRO_DIST");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_MICRO_ANG)) == "S_MICRO_ANG");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_WATER_DEPTH)) == "S_WATER_DEPTH");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_SLOPE_FWD)) == "S_SLOPE_FWD");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_OXYGEN)) == "S_OXYGEN");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_HYDRATION)) == "S_HYDRATION");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_PITCH)) == "S_PITCH");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_LIMB_CONTACT)) == "S_LIMB_CONTACT");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_VIS_PITCH)) == "S_VIS_PITCH");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_SOCIAL_ANG)) == "S_SOCIAL_ANG");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_SOCIAL_DIST)) == "S_SOCIAL_DIST");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_KIN_DENSITY)) == "S_KIN_DENSITY");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_VIS_REL)) == "S_VIS_REL");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_DOM_DIFF)) == "S_DOM_DIFF");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_PACK_TGT_ANG)) == "S_PACK_TGT_ANG");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_ALARM)) == "S_ALARM");
    CC_CHECK(std::string(cc::gp_register_name(cc::S_SOCIAL_ROLE)) == "S_SOCIAL_ROLE");
    CC_CHECK(std::string(cc::gp_register_name(cc::O_GAIT_DRIVE)) == "O_GAIT_DRIVE");
    CC_CHECK(std::string(cc::gp_register_name(cc::O_PITCH_JUMP)) == "O_PITCH_JUMP");
    CC_CHECK(std::string(cc::gp_register_name(cc::O_LIMB_ACTION)) == "O_LIMB_ACTION");
    CC_CHECK(std::string(cc::gp_register_name(cc::O_COLOR_RGB)) == "O_COLOR_RGB");
    CC_CHECK(std::string(cc::gp_register_name(cc::O_SOCIAL_COHESION)) == "O_SOCIAL_COHESION");
    CC_CHECK(std::string(cc::gp_register_name(cc::O_SOCIAL_SIGNAL)) == "O_SOCIAL_SIGNAL");
    CC_CHECK(std::string(cc::gp_register_name(cc::O_SHARE_CARE)) == "O_SHARE_CARE");
    CC_CHECK(std::string(cc::gp_register_name(cc::O_DOMINANCE)) == "O_DOMINANCE");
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

    cc::GpProgram p{};
    uint8_t n = 0;
    p.code[n++] = cc::gp_inst_imm(cc::M0, 2.5f);
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Add, cc::M1, cc::S_ENERGY, cc::S_HP);
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Sub, cc::M2, cc::M0, cc::S_ENERGY);
    p.code[n++] = cc::gp_inst_binary_imm(cc::GpOpcode::Mul, cc::M3, cc::M0, 4.0f);
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Div, cc::M4, cc::M3, cc::M0);
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Div, cc::M5, cc::M3, cc::S_SUN);
    p.code[n++] = cc::gp_inst_binary_imm(cc::GpOpcode::Mod, cc::M6, cc::S_PLANT, 1.0f);
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Mod, cc::M7, cc::S_PLANT, cc::S_SUN);
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Neg, cc::M8, cc::M0);
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Abs, cc::M9, cc::S_DETRITUS);
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Sqrt, cc::M10, cc::S_DETRITUS);
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Min, cc::M11, cc::M0, cc::M4);
    p.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Max, cc::M12, cc::M0, cc::M4);
    p.code[n++] = cc::gp_inst_ternary(cc::GpOpcode::Clamp, cc::M13, cc::M0, cc::M1, cc::S_SUN);
    p.code[n++] = cc::gp_inst_binary_imm(
        cc::GpOpcode::Add, cc::M14, cc::S_ENERGY, 0.25f, cc::kGpFlagNegA | cc::kGpFlagNegB
    );
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Sin, cc::O_GAIT_DRIVE, cc::S_SUN);
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Cos, cc::O_TURN, cc::S_SUN);
    p.code[n++] = cc::gp_inst_unary(cc::GpOpcode::Tanh, cc::O_PITCH_JUMP, cc::M1);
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

    cc::GpProgram p2{};
    n = 0;
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::CmpLt, cc::M0, cc::S_HP, cc::S_ENERGY);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::CmpLe, cc::M1, cc::S_ENERGY, cc::S_ENERGY);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::CmpGt, cc::M2, cc::S_HP, cc::S_ENERGY);
    p2.code[n++] = cc::gp_inst_binary_imm(cc::GpOpcode::CmpEq, cc::M3, cc::S_ENERGY, 0.75f);
    p2.code[n++] = cc::gp_inst_ternary(cc::GpOpcode::Select, cc::M4, cc::M0, cc::S_ENERGY, cc::S_HP);
    p2.code[n++] = cc::gp_inst_ternary(cc::GpOpcode::Select, cc::M5, cc::M2, cc::S_ENERGY, cc::S_HP);
    p2.code[n++] = cc::gp_inst_imm(cc::M6, 3.0f);
    p2.code[n++] = cc::gp_inst_imm(cc::M7, 5.0f);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::BitAnd, cc::M8, cc::M6, cc::M7);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::BitOr, cc::M9, cc::M6, cc::M7);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::BitXor, cc::M10, cc::M6, cc::M7);
    p2.code[n++] = cc::gp_inst_unary(cc::GpOpcode::BitNot, cc::M11, cc::M8);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Step, cc::M12, cc::S_ENERGY, cc::S_HP);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Step, cc::M13, cc::S_HP, cc::S_ENERGY);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Pulse, cc::M14, cc::M0, cc::M2);
    p2.code[n++] = cc::gp_inst_binary(cc::GpOpcode::Pulse, cc::M15, cc::M0, cc::M1);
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

    cc::GpProgram counter{};
    counter.code[0] = cc::gp_inst_binary_imm(cc::GpOpcode::Add, cc::M0, cc::M0, 1.0f);
    counter.code[1] = cc::gp_inst_binary_imm(cc::GpOpcode::Mul, cc::O_GAIT_DRIVE, cc::M0, 0.125f);
    counter.length = 2;

    for (int t = 1; t <= 5; ++t) {
        cc::execute_gp_program(counter, sensors, mem, out);
        CC_CHECK_NEAR(mem[0], static_cast<float>(t), 1e-4f);
        CC_CHECK_NEAR(out[0], static_cast<float>(t) * 0.125f, 1e-5f);
    }

    cc::GpProgram branch_prog{};
    branch_prog.code[0] = cc::gp_inst_branch(cc::GpOpcode::JmpIf, cc::S_ENERGY, 2);
    branch_prog.code[1] = cc::gp_inst_imm(cc::O_GAIT_DRIVE, -1.0f);
    branch_prog.code[2] = cc::gp_inst_imm(cc::O_TURN, 0.5f);
    branch_prog.length = 3;

    sensors[cc::S_ENERGY] = 0.5f;
    cc::execute_gp_program(branch_prog, sensors, mem, out);
    CC_CHECK_NEAR(out[0], 0.0f, 1e-6f);
    CC_CHECK_NEAR(out[1], 0.5f, 1e-4f);

    sensors[cc::S_ENERGY] = 0.0f;
    cc::execute_gp_program(branch_prog, sensors, mem, out);
    CC_CHECK_NEAR(out[0], -1.0f, 1e-4f);
    CC_CHECK_NEAR(out[1], 0.5f, 1e-4f);

    cc::GpProgram loop_prog{};
    loop_prog.code[0] = cc::gp_inst_binary_imm(cc::GpOpcode::Add, cc::M1, cc::M1, 1.0f);
    loop_prog.code[1] = cc::gp_inst_branch(cc::GpOpcode::Jmp, cc::S_ENERGY, -1);
    loop_prog.length = 2;

    mem.fill(0.0f);
    const uint32_t steps = cc::execute_gp_program(loop_prog, sensors, mem, out);
    CC_CHECK_EQ(steps, cc::kMaxVmSteps);
    CC_CHECK_NEAR(mem[1], static_cast<float>(cc::kMaxVmSteps / 2U), 1e-4f);

    cc::GpProgram oob_prog{};
    oob_prog.code[0] = cc::gp_inst_branch(cc::GpOpcode::Jmp, cc::S_ENERGY, -50);
    oob_prog.code[1] = cc::gp_inst_imm(cc::O_GAIT_DRIVE, 1.0f);
    oob_prog.length = 2;
    const uint32_t oob_steps = cc::execute_gp_program(oob_prog, sensors, mem, out);
    CC_CHECK_EQ(oob_steps, 1U);
    CC_CHECK_NEAR(out[0], 0.0f, 1e-6f);
}

void test_3d_actuator_mapping_and_guards() {
    std::array<float, cc::kGpOutputCount> outputs{};
    outputs[cc::O_GAIT_DRIVE - cc::kGpOutputBase] = 2.5f;   // Clamps to 1.0
    outputs[cc::O_TURN - cc::kGpOutputBase] = -3.0f;        // Clamps to -1.0
    outputs[cc::O_PITCH_JUMP - cc::kGpOutputBase] = 0.75f;
    outputs[cc::O_LIMB_ACTION - cc::kGpOutputBase] = -0.60f;
    outputs[cc::O_INGEST - cc::kGpOutputBase] = 0.9f;
    outputs[cc::O_LATCH - cc::kGpOutputBase] = 0.8f;
    outputs[cc::O_VENOM - cc::kGpOutputBase] = 0.4f;
    outputs[cc::O_PHERO0 - cc::kGpOutputBase] = 0.3f;
    outputs[cc::O_PHERO1 - cc::kGpOutputBase] = 0.5f;
    outputs[cc::O_PHERO2 - cc::kGpOutputBase] = 0.7f;
    outputs[cc::O_COLOR_RGB - cc::kGpOutputBase] = 0.8f;
    outputs[cc::O_GLOW - cc::kGpOutputBase] = 0.6f;
    outputs[cc::O_DORMANT - cc::kGpOutputBase] = 1.0f;
    outputs[cc::O_SPORE - cc::kGpOutputBase] = 0.2f;
    outputs[cc::O_REPRO_ASEX - cc::kGpOutputBase] = 0.9f;
    outputs[cc::O_REPRO_SEX - cc::kGpOutputBase] = 0.9f;
    outputs[cc::O_SOCIAL_COHESION - cc::kGpOutputBase] = 0.85f;
    outputs[cc::O_SOCIAL_SIGNAL - cc::kGpOutputBase] = -0.75f;
    outputs[cc::O_SHARE_CARE - cc::kGpOutputBase] = 0.90f;
    outputs[cc::O_DOMINANCE - cc::kGpOutputBase] = 0.65f;

    const cc::ActuatorState act = cc::actuators_from_gp_outputs(outputs);
    CC_CHECK_NEAR(act.gait_drive, 1.0f, 1e-5f);
    CC_CHECK_NEAR(act.thrust, 1.0f, 1e-5f);
    CC_CHECK_NEAR(act.turn, -1.0f, 1e-5f);
    CC_CHECK_NEAR(act.pitch_jump, 0.75f, 1e-5f);
    CC_CHECK_NEAR(act.limb_action, -0.60f, 1e-5f);
    CC_CHECK_NEAR(act.ingest, 0.9f, 1e-5f);
    CC_CHECK_NEAR(act.latch, 0.8f, 1e-5f);
    CC_CHECK_NEAR(act.venom, 0.4f, 1e-5f);
    CC_CHECK_NEAR(act.pheromone_emit[0], 0.3f, 1e-5f);
    CC_CHECK_NEAR(act.pheromone_emit[1], 0.5f, 1e-5f);
    CC_CHECK_NEAR(act.pheromone_emit[2], 0.7f, 1e-5f);
    CC_CHECK_NEAR(act.color_shift, 0.8f, 1e-5f);
    CC_CHECK(act.color_shift_r > 0.5f);
    CC_CHECK_NEAR(act.color_glow, 0.6f, 1e-5f);
    CC_CHECK(act.want_dormant);
    CC_CHECK(!act.want_spore);
    CC_CHECK(act.want_reproduce_asexual);
    CC_CHECK(act.want_reproduce_sexual);
    CC_CHECK_NEAR(act.social_cohesion, 0.85f, 1e-5f);
    CC_CHECK_NEAR(act.social_signal, -0.75f, 1e-5f);
    CC_CHECK_NEAR(act.share_care, 0.90f, 1e-5f);
    CC_CHECK_NEAR(act.dominance_act, 0.65f, 1e-5f);

    // NaN / Inf & corrupt instruction guard
    std::array<float, cc::kGpSensorCount> sensors{};
    sensors[cc::S_ENERGY] = std::numeric_limits<float>::quiet_NaN();
    sensors[cc::S_HP] = std::numeric_limits<float>::infinity();
    sensors[cc::S_WATER_DEPTH] = -std::numeric_limits<float>::infinity();
    std::array<float, cc::kGpMemoryCount> mem{};
    mem[0] = std::numeric_limits<float>::quiet_NaN();
    mem[1] = 1e30f;

    cc::GpProgram p{};
    p.code[0] = cc::gp_inst_binary(cc::GpOpcode::Mul, cc::M2, cc::M1, cc::M1);
    p.code[1] = cc::gp_inst_binary(cc::GpOpcode::Add, cc::O_GAIT_DRIVE, cc::S_ENERGY, cc::M0);
    p.code[2] = cc::GpInstruction{255U, 0U, 200U, 201U, 202U, 255U, 0};
    p.length = 3;

    (void)cc::execute_gp_program(p, sensors, mem, outputs);
    for (float m : mem) {
        CC_CHECK(std::isfinite(m));
        CC_CHECK(std::abs(m) <= cc::kGpRegClamp + 1e-3f);
    }
    const cc::ActuatorState safe_act = cc::actuators_from_gp_outputs(outputs);
    CC_CHECK(std::isfinite(safe_act.gait_drive) && safe_act.gait_drive >= -1.0f && safe_act.gait_drive <= 1.0f);

    cc::GpProgram empty{};
    empty.length = 0;
    CC_CHECK_EQ(cc::execute_gp_program(empty, sensors, mem, outputs), 0U);
    for (float o : outputs) {
        CC_CHECK_NEAR(o, 0.0f, 1e-6f);
    }
}

void test_disassembler_and_all_8_archetype_programs() {
    // Disassembler check on all 8 archetypes + aquatic-origin seed.
    for (uint32_t a = 0; a < cc::kArchetypeCount; ++a) {
        const auto prog = cc::make_archetype_program(a);
        CC_CHECK(prog.length >= 6U && prog.length <= cc::kMaxGpInstructions);
        const std::string text = cc::disassemble_program(prog);
        CC_CHECK(!text.empty());
    }
    const auto seed_prog = cc::make_aquatic_origin_seed_program();
    CC_CHECK(seed_prog.length >= 6U);

    // Branch disassembly includes goto target.
    const auto jmp_inst = cc::gp_inst_branch(cc::GpOpcode::JmpIfNot, cc::S_WATER_DEPTH, 3);
    const std::string jmp_str = cc::disassemble_instruction(jmp_inst, 4);
    CC_CHECK(jmp_str.find("04:") != std::string::npos);
    CC_CHECK(jmp_str.find("S_WATER_DEPTH") != std::string::npos);
    CC_CHECK(jmp_str.find("goto 7") != std::string::npos);

    std::array<float, cc::kGpSensorCount> sensors{};
    std::array<float, cc::kGpMemoryCount> mem{};
    std::array<float, cc::kGpOutputCount> out{};

    // 1. Aquatic Hunter tracks 3D non-groupmate prey (yaw + pitch), strikes (O_LIMB_ACTION), flashes aposematic glow.
    sensors.fill(0.0f);
    sensors[cc::S_WATER_DEPTH] = 0.50f;
    sensors[cc::S_VIS_CLASS] = static_cast<float>(cc::VisionTargetClass::Creature);
    sensors[cc::S_VIS_REL] = static_cast<float>(cc::VisionSocialRelation::PreyOrThreat);
    sensors[cc::S_VIS_ANG] = 0.4f;
    sensors[cc::S_VIS_PITCH] = 0.35f;
    sensors[cc::S_VIS_DIST] = 0.25f;
    sensors[cc::S_ENERGY] = 0.85f;
    cc::execute_gp_program(cc::make_aquatic_hunter_program(), sensors, mem, out);
    const auto act_ah = cc::actuators_from_gp_outputs(out);
    CC_CHECK(act_ah.gait_drive > 0.9f);
    CC_CHECK(act_ah.turn > 0.5f);
    CC_CHECK(act_ah.pitch_jump > 0.5f);
    CC_CHECK(act_ah.limb_action > 0.5f);
    CC_CHECK(act_ah.color_shift > 0.4f);
    CC_CHECK(act_ah.color_glow > 0.2f);
    CC_CHECK(act_ah.social_signal > 0.5f);
    CC_CHECK(act_ah.want_reproduce_asexual);

    // Aquatic Hunter ignores visible groupmates as prey!
    sensors[cc::S_VIS_REL] = static_cast<float>(cc::VisionSocialRelation::Groupmate);
    cc::execute_gp_program(cc::make_aquatic_hunter_program(), sensors, mem, out);
    const auto act_ah_mate = cc::actuators_from_gp_outputs(out);
    CC_CHECK(act_ah_mate.limb_action < 0.1f);
    CC_CHECK(act_ah_mate.color_glow < 0.1f);

    // 2. Quadruped Meadow Grazer turns & hops upward when caught in water!
    sensors.fill(0.0f);
    sensors[cc::S_WATER_DEPTH] = 0.25f; // Submerged!
    sensors[cc::S_OXYGEN] = 0.40f;
    sensors[cc::S_ENERGY] = 0.60f;
    mem.fill(0.0f);
    cc::execute_gp_program(cc::make_quadruped_grazer_program(), sensors, mem, out);
    const auto act_qg = cc::actuators_from_gp_outputs(out);
    CC_CHECK(act_qg.turn > 0.8f);
    CC_CHECK(act_qg.pitch_jump > 0.5f);

    // 3. Raptorial Land Predator pounces (O_PITCH_JUMP) when grounded & close to non-groupmate prey!
    sensors.fill(0.0f);
    sensors[cc::S_WATER_DEPTH] = -0.30f; // On land
    sensors[cc::S_LIMB_CONTACT] = 0.80f; // Grounded
    sensors[cc::S_VIS_CLASS] = static_cast<float>(cc::VisionTargetClass::Creature);
    sensors[cc::S_VIS_REL] = static_cast<float>(cc::VisionSocialRelation::PreyOrThreat);
    sensors[cc::S_VIS_DIST] = 0.25f;
    sensors[cc::S_VIS_ANG] = -0.35f;
    mem.fill(0.0f);
    cc::execute_gp_program(cc::make_raptorial_predator_program(), sensors, mem, out);
    const auto act_rp = cc::actuators_from_gp_outputs(out);
    CC_CHECK(act_rp.gait_drive > 0.9f);
    CC_CHECK(act_rp.turn < -0.5f);
    CC_CHECK(act_rp.pitch_jump > 0.8f);
    CC_CHECK(act_rp.limb_action > 0.8f);

    // 4. Kelp Autotroph anchors underwater, hibernates in dark low-energy, spores when full.
    sensors.fill(0.0f);
    sensors[cc::S_WATER_DEPTH] = 0.40f;
    sensors[cc::S_SUN] = 0.02f;
    sensors[cc::S_ENERGY] = 0.10f;
    mem.fill(0.0f);
    cc::execute_gp_program(cc::make_kelp_autotroph_program(), sensors, mem, out);
    const auto act_kd = cc::actuators_from_gp_outputs(out);
    CC_CHECK(act_kd.latch > 0.5f);
    CC_CHECK(act_kd.want_dormant);

    sensors[cc::S_SUN] = 0.95f;
    sensors[cc::S_ENERGY] = 0.90f;
    cc::execute_gp_program(cc::make_kelp_autotroph_program(), sensors, mem, out);
    const auto act_kf = cc::actuators_from_gp_outputs(out);
    CC_CHECK(!act_kf.want_dormant);
    CC_CHECK(act_kf.want_spore);
    CC_CHECK(act_kf.want_reproduce_asexual);

    // 5. Armored Scavenger engages Grip anchor on steep cliff slopes (S_SLOPE_FWD > 0.4).
    sensors.fill(0.0f);
    sensors[cc::S_SLOPE_FWD] = 0.65f;
    sensors[cc::S_HP] = 0.50f;
    mem.fill(0.0f);
    cc::execute_gp_program(cc::make_armored_scavenger_program(), sensors, mem, out);
    const auto act_as = cc::actuators_from_gp_outputs(out);
    CC_CHECK(act_as.latch > 0.5f);
    CC_CHECK(act_as.pheromone_emit[1] > 0.4f);
}

} // namespace

int main() {
    CC_RUN_TEST(test_instruction_packing_and_immediates);
    CC_RUN_TEST(test_all_opcodes_and_flags);
    CC_RUN_TEST(test_persistent_memory_and_bounded_branching);
    CC_RUN_TEST(test_3d_actuator_mapping_and_guards);
    CC_RUN_TEST(test_disassembler_and_all_8_archetype_programs);
    return cc_test::summary("test_gp_vm");
}
